from collections import defaultdict
from collections.abc import Iterable, Iterator
from itertools import chain
from typing import TypeVar

T = TypeVar("T")

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from rank_bm25 import BM25Okapi

from app.vector_store import get_embedder, get_vector_store
from app.config import TOP_K, HYBRID_WEIGHTS


class BM25RetrieverLocal(BaseRetriever):
    docs: list[Document]
    bm25: BM25Okapi
    search_kwargs: dict = {"k": TOP_K}

    model_config = {"arbitrary_types_allowed": True}

    @classmethod
    def from_docs(cls, docs: list[Document], k: int = TOP_K):
        texts = [d.page_content for d in docs]
        tokenized = [t.split() for t in texts]
        bm25 = BM25Okapi(tokenized)
        return cls(docs=docs, bm25=bm25, search_kwargs={"k": k})

    def _get_relevant_documents(self, query: str, **kwargs) -> list[Document]:
        k = kwargs.get("k", self.search_kwargs.get("k", TOP_K))
        tokenized_query = query.split()
        scores = self.bm25.get_scores(tokenized_query)
        top_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:k]
        return [self.docs[i] for i in top_indices]


def _unique_by_key(iterable: Iterable[T], key) -> Iterator[T]:
    seen: set = set()
    for e in iterable:
        if (k := key(e)) not in seen:
            seen.add(k)
            yield e


class EnsembleRetriever(BaseRetriever):
    retrievers: list[BaseRetriever]
    weights: list[float]
    c: int = 60

    model_config = {"arbitrary_types_allowed": True}

    def _get_relevant_documents(self, query: str, **kwargs) -> list[Document]:
        doc_lists = [r.invoke(query) for r in self.retrievers]
        return self._weighted_reciprocal_rank(doc_lists)

    def _weighted_reciprocal_rank(self, doc_lists: list[list[Document]]) -> list[Document]:
        rrf_score: dict[str, float] = defaultdict(float)
        for doc_list, weight in zip(doc_lists, self.weights):
            for rank, doc in enumerate(doc_list, start=1):
                rrf_score[doc.page_content] += weight / (rank + self.c)
        all_docs = chain.from_iterable(doc_lists)
        return sorted(
            _unique_by_key(all_docs, lambda d: d.page_content),
            reverse=True,
            key=lambda d: rrf_score[d.page_content],
        )


class HybridRetriever:
    def __init__(self):
        self.embedder = get_embedder()
        self.vector_store = get_vector_store(self.embedder)
        self._bm25_retriever = None

    def build_index(self, docs: list[Document]):
        self.vector_store.add_documents(docs)
        self._bm25_retriever = BM25RetrieverLocal.from_docs(docs, k=TOP_K)

    def warm_index(self, docs: list[Document]):
        self._bm25_retriever = BM25RetrieverLocal.from_docs(docs, k=TOP_K)

    def reset(self):
        self.vector_store = get_vector_store(self.embedder)
        self._bm25_retriever = None

    def as_retriever(self, k: int = TOP_K):
        if self._bm25_retriever is None:
            raise RuntimeError("Index not built yet")

        vector_retriever = self.vector_store.as_retriever(
            search_kwargs={"k": k}
        )

        self._bm25_retriever.search_kwargs = {"k": k}

        return EnsembleRetriever(
            retrievers=[vector_retriever, self._bm25_retriever],
            weights=[HYBRID_WEIGHTS["vector"], HYBRID_WEIGHTS["bm25"]],
        )
