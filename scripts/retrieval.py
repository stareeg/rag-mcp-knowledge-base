from __future__ import annotations

import json
import pickle
from dataclasses import asdict, dataclass
from typing import Any

from config import BM25_PATH, CHROMA_DIR, COLLECTION_NAME
from openrouter_client import get_embeddings, load_openrouter_api_key
from rerank import llm_rerank

_service: "KnowledgeBaseService | None" = None


@dataclass
class SearchHit:
    rank: int
    document_id: str
    chunk_id: str
    source: str
    score: float
    text: str
    title: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def chunk_key(doc: Any) -> str:
    return doc.metadata.get("chunk_id") or f"{doc.metadata.get('document_id')}:hash:{hash(doc.page_content)}"


def reciprocal_rank_fusion(rankings: list[list[Any]], k: int = 60) -> list[tuple[Any, float]]:
    best_doc_by_key: dict[str, Any] = {}
    scores: dict[str, float] = {}

    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            key = chunk_key(doc)
            best_doc_by_key[key] = doc
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)

    return [
        (best_doc_by_key[key], score)
        for key, score in sorted(scores.items(), key=lambda item: item[1], reverse=True)
    ]


def doc_to_hit(doc: Any, score: float, rank: int) -> SearchHit:
    meta = doc.metadata
    text = doc.page_content.strip()
    snippet = text if len(text) <= 500 else text[:497] + "..."
    return SearchHit(
        rank=rank,
        document_id=meta.get("document_id", "unknown"),
        chunk_id=meta.get("chunk_id", "unknown"),
        source=meta.get("source", "unknown"),
        score=round(score, 4),
        text=snippet,
        title=meta.get("title"),
    )


def format_search_results(query: str, hits: list[SearchHit]) -> str:
    if not hits:
        return f"Запрос: {query}\nНайдено фрагментов: 0\n\nНичего не найдено."

    lines = [f"Запрос: {query}", f"Найдено фрагментов: {len(hits)}", ""]
    for hit in hits:
        lines.append(
            f"{hit.rank}. document_id={hit.document_id}, chunk_id={hit.chunk_id}, "
            f"score={hit.score}, rank={hit.rank}"
        )
        lines.append(f"   source={hit.source}")
        if hit.title:
            lines.append(f"   title={hit.title}")
        lines.append(f"   text={hit.text}")
        lines.append("")
    return "\n".join(lines).rstrip()


class KnowledgeBaseService:
    def __init__(self) -> None:
        self.chroma_dir = CHROMA_DIR
        self.bm25_path = BM25_PATH
        self.collection_name = COLLECTION_NAME
        self._loaded = False

    def _load(self) -> None:
        if self._loaded:
            return

        load_openrouter_api_key()
        if not self.chroma_dir.exists():
            raise RuntimeError(
                f"Индекс Chroma не найден: {self.chroma_dir}. Сначала запусти python main.py ingest"
            )
        if not self.bm25_path.exists():
            raise RuntimeError(
                f"Индекс BM25 не найден: {self.bm25_path}. Сначала запусти python main.py ingest"
            )

        import chromadb
        from langchain_chroma import Chroma

        embeddings = get_embeddings()
        client = chromadb.PersistentClient(path=str(self.chroma_dir))
        self.vectorstore = Chroma(
            client=client,
            collection_name=self.collection_name,
            embedding_function=embeddings,
        )
        with open(self.bm25_path, "rb") as file:
            self.bm25_retriever = pickle.load(file)
        self._loaded = True

    def run_vector_search(self, query: str, k: int, *, document_id: str | None = None) -> list[Any]:
        self._load()
        kwargs: dict[str, Any] = {"k": k}
        if document_id:
            kwargs["filter"] = {"document_id": document_id}
        return self.vectorstore.similarity_search(query, **kwargs)

    def run_bm25_search(self, query: str, k: int, *, document_id: str | None = None) -> list[Any]:
        self._load()
        self.bm25_retriever.k = max(k * 3, k)
        docs = self.bm25_retriever.invoke(query)
        if document_id:
            docs = [doc for doc in docs if doc.metadata.get("document_id") == document_id]
        return docs[:k]

    def hybrid_search(
        self,
        query: str,
        k: int = 5,
        *,
        document_id: str | None = None,
        rerank: bool = True,
    ) -> list[SearchHit]:
        if k < 1 or k > 20:
            raise ValueError("k должно быть от 1 до 20")

        # При реранке достаём пул кандидатов пошире (top-N), а LLM сводит его к top-k.
        pool = min(max(k * 4, 20), 30) if rerank else max(k * 2, k)
        vector_docs = self.run_vector_search(query, pool, document_id=document_id)
        bm25_docs = self.run_bm25_search(query, pool, document_id=document_id)
        fused = reciprocal_rank_fusion([vector_docs, bm25_docs])
        score_by_key = {chunk_key(doc): score for doc, score in fused}
        candidates = [doc for doc, _ in fused]

        if rerank and len(candidates) > 1:
            ordered = llm_rerank(query, candidates[:pool], k)
        else:
            ordered = candidates[:k]

        # rank = позиция после реранка; score = исходная RRF-оценка retrieval-а.
        return [
            doc_to_hit(doc, score_by_key.get(chunk_key(doc), 0.0), rank)
            for rank, doc in enumerate(ordered, start=1)
        ]

    def corpus_stats(self) -> dict[str, Any]:
        self._load()
        collection = self.vectorstore._collection  # noqa: SLF001
        raw = collection.get(include=["metadatas"])
        metadatas = raw.get("metadatas") or []

        document_ids = sorted({m.get("document_id") for m in metadatas if m.get("document_id")})
        sources = sorted({m.get("source") for m in metadatas if m.get("source")})
        titles = sorted({m.get("title") for m in metadatas if m.get("title")})

        return {
            "collection_name": self.collection_name,
            "chroma_dir": str(self.chroma_dir),
            "bm25_path": str(self.bm25_path),
            "chunk_count": len(metadatas),
            "document_count": len(document_ids),
            "document_ids": document_ids,
            "sources": sources,
            "titles": titles,
        }


def get_service() -> KnowledgeBaseService:
    global _service
    if _service is None:
        _service = KnowledgeBaseService()
    return _service


def hybrid_search(
    query: str, k: int = 5, *, document_id: str | None = None, rerank: bool = True
) -> list[SearchHit]:
    return get_service().hybrid_search(query, k=k, document_id=document_id, rerank=rerank)


def format_hybrid_search(
    query: str, k: int = 5, *, document_id: str | None = None, rerank: bool = True
) -> str:
    hits = hybrid_search(query, k=k, document_id=document_id, rerank=rerank)
    return format_search_results(query, hits)


def corpus_stats_text() -> str:
    stats = get_service().corpus_stats()
    return json.dumps(stats, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or "регулятивная песочница"
    print(format_hybrid_search(q, k=3))
