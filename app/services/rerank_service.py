"""RAG 重排服务。

先用向量检索召回较多候选，再用 LLM 对候选片段与问题的相关性打分，
最终保留得分最高的 Top K。重排失败时由调用方回退到原始向量排序。
"""

from textwrap import dedent
from typing import List

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_qwq import ChatQwen
from loguru import logger
from pydantic import BaseModel, Field

from app.config import config


class RerankItem(BaseModel):
    """单个候选片段的重排结果。"""

    index: int = Field(description="候选片段编号，从 1 开始")
    score: float = Field(description="相关性分数，0 到 100，越高越相关")
    reason: str = Field(default="", description="简短说明命中原因")


class RerankResult(BaseModel):
    """LLM 重排输出。"""

    items: List[RerankItem] = Field(description="候选片段相关性排序结果")


rerank_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            dedent(
                """
                你是 RAG 检索重排器。请根据用户问题判断候选文档片段的相关性。

                打分标准：
                - 90-100：直接回答问题，包含关键步骤、条件、参数或结论
                - 70-89：高度相关，但信息不完整
                - 40-69：主题相关，但只能提供背景或间接线索
                - 0-39：基本无关

                要求：
                - 只能使用候选片段中的信息进行判断
                - 不要编造候选片段不存在的内容
                - 返回所有候选片段的 index、score、reason
                - index 必须使用候选片段前标注的编号
                """
            ).strip(),
        ),
        (
            "human",
            "用户问题：\n{query}\n\n候选片段：\n{candidates}",
        ),
    ]
)


class RerankService:
    """基于 LLM 的候选文档重排。"""

    def __init__(self) -> None:
        self.model_name = config.rag_model

    def rerank(self, query: str, docs: List[Document], top_k: int) -> List[Document]:
        """对向量召回结果做重排。

        Args:
            query: 用户查询。
            docs: 向量召回候选，按原始相似度排序。
            top_k: 最终保留数量。

        Returns:
            重排后的文档列表。若候选数量不足，直接返回原列表前 top_k 个。
        """
        if not docs:
            return []
        if len(docs) <= top_k:
            return docs[:top_k]

        candidates_text = self._format_candidates(docs)
        llm = ChatQwen(
            model=self.model_name,
            api_key=config.dashscope_api_key,
            temperature=0,
        )
        chain = rerank_prompt | llm.with_structured_output(RerankResult)

        try:
            result = chain.invoke(
                {
                    "query": query,
                    "candidates": candidates_text,
                }
            )
            ranked_docs = self._apply_rankings(docs, result.items, top_k)
            logger.info(
                "RAG rerank completed: candidates={}, selected={}",
                len(docs),
                len(ranked_docs),
            )
            return ranked_docs
        except Exception as e:
            logger.warning("RAG rerank failed, fallback to vector order: {}", e)
            return docs[:top_k]

    def _format_candidates(self, docs: List[Document]) -> str:
        parts: list[str] = []
        max_chars = max(100, config.rag_rerank_max_chars)
        for i, doc in enumerate(docs, 1):
            metadata = doc.metadata or {}
            source = metadata.get("_file_name", "未知来源")
            headers = [
                str(metadata[key])
                for key in ("h1", "h2", "h3")
                if metadata.get(key)
            ]
            title = " > ".join(headers) if headers else "无标题"
            content = doc.page_content[:max_chars]
            if len(doc.page_content) > max_chars:
                content += "..."
            parts.append(
                dedent(
                    f"""
                    [候选 {i}]
                    来源：{source}
                    标题：{title}
                    内容：{content}
                    """
                ).strip()
            )
        return "\n\n".join(parts)

    @staticmethod
    def _apply_rankings(
        docs: List[Document],
        items: List[RerankItem],
        top_k: int,
    ) -> List[Document]:
        """把 LLM 评分映射回原始 Document，并保留未评分候选作为兜底。"""
        by_index = {i: doc for i, doc in enumerate(docs, 1)}
        seen: set[int] = set()
        ranked: list[tuple[float, int, Document]] = []

        for item in items:
            if item.index not in by_index or item.index in seen:
                continue
            seen.add(item.index)
            doc = by_index[item.index]
            doc.metadata = dict(doc.metadata or {})
            doc.metadata["_rerank_score"] = item.score
            doc.metadata["_rerank_reason"] = item.reason
            ranked.append((item.score, item.index, doc))

        # 未被模型返回的候选按原向量排序追加，避免结构化输出漏项导致结果过少。
        for index, doc in by_index.items():
            if index in seen:
                continue
            doc.metadata = dict(doc.metadata or {})
            doc.metadata.setdefault("_rerank_score", None)
            doc.metadata.setdefault("_rerank_reason", "未被重排模型返回，保留原始向量排序")
            ranked.append((-1.0, index, doc))

        ranked.sort(key=lambda row: (-row[0], row[1]))
        return [doc for _, _, doc in ranked[:top_k]]


rerank_service = RerankService()
