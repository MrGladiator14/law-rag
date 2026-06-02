from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from app.config import NVIDIA_API_KEY, NVIDIA_BASE_URL, LLM_MODEL, LLM_MAX_TOKENS
from app.retriever import HybridRetriever


SYSTEM_PROMPT = """You are a legal research assistant. Answer using **only** the provided context.
If the context is insufficient, say so.
Cite the source document name.

Context:
{context}"""


class RAGEngine:
    def __init__(self):
        self.retriever = HybridRetriever()

    def rebuild_index(self, docs: list):
        self.retriever.build_index(docs)

    def warm_index(self, docs: list):
        self.retriever.warm_index(docs)

    def query(self, question: str, top_k: int = 5) -> dict:
        llm = ChatNVIDIA(
            model=LLM_MODEL,
            api_key=NVIDIA_API_KEY,
            base_url=NVIDIA_BASE_URL,
            temperature=0.1,
            max_completion_tokens=LLM_MAX_TOKENS,
        )

        prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human", "{question}"),
        ])

        ensemble = self.retriever.as_retriever(k=top_k)

        chain = (
            {"context": ensemble | _format_docs, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
        )

        answer = chain.invoke(question)

        retrieved = ensemble.invoke(question)
        sources = [
            {
                "source": d.metadata.get("source", "unknown"),
                "page": d.metadata.get("page", 0),
                "snippet": d.page_content[:300],
            }
            for d in retrieved
        ]

        return {"answer": answer, "sources": sources}


def _format_docs(docs):
    return "\n\n".join(
        f"[Source: {d.metadata.get('source', 'unknown')}] {d.page_content}"
        for d in docs
    )
