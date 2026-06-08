from __future__ import annotations

import argparse
import pickle
import re
import shutil
from pathlib import Path

from config import (
    BM25_PATH,
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    CORPUS_DIR,
    REPO_ROOT,
)
from openrouter_client import get_embeddings, load_openrouter_api_key
from retrieval import format_hybrid_search


def extract_title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("# "):
            return line[2:].strip()
    return fallback


def document_id_from_filename(path: Path) -> str:
    match = re.match(r"doc_(\d+)", path.stem)
    if match:
        return f"doc_{match.group(1)}"
    return path.stem


def load_corpus_documents(corpus_dir: Path) -> list[tuple[Path, str]]:
    if not corpus_dir.exists():
        raise FileNotFoundError(f"Папка с корпусом не найдена: {corpus_dir}")

    files = sorted(corpus_dir.glob("*.md")) + sorted(corpus_dir.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"В {corpus_dir} нет файлов md или txt")

    loaded: list[tuple[Path, str]] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        if text.strip():
            loaded.append((path, text))
    return loaded


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if chunk_size <= overlap:
        raise ValueError("chunk_size должен быть больше overlap")
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def build_chunks(corpus_dir: Path):
    from langchain_core.documents import Document

    all_chunks: list[Document] = []
    for path, text in load_corpus_documents(corpus_dir):
        document_id = document_id_from_filename(path)
        title = extract_title(text, fallback=path.stem)
        source = str(path.relative_to(REPO_ROOT)).replace("\\", "/")

        for idx, chunk_text in enumerate(split_text(text, CHUNK_SIZE, CHUNK_OVERLAP), start=1):
            chunk_id = f"{document_id}_chunk_{idx:03d}"
            all_chunks.append(
                Document(
                    page_content=chunk_text,
                    metadata={
                        "document_id": document_id,
                        "chunk_id": chunk_id,
                        "source": source,
                        "title": title,
                    },
                )
            )
    return all_chunks


def run_ingest(*, reset: bool = True) -> int:
    load_openrouter_api_key()

    import chromadb
    from langchain_chroma import Chroma
    from langchain_community.retrievers import BM25Retriever

    chunks = build_chunks(CORPUS_DIR)
    print(f"Корпус: {CORPUS_DIR}")
    print(f"Документов: {len(load_corpus_documents(CORPUS_DIR))}")
    print(f"Фрагментов: {len(chunks)}")

    if reset:
        if CHROMA_DIR.exists():
            shutil.rmtree(CHROMA_DIR)
        if BM25_PATH.exists():
            BM25_PATH.unlink()
    CHROMA_DIR.parent.mkdir(parents=True, exist_ok=True)

    embeddings = get_embeddings()
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    vectorstore = Chroma(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
    )
    vectorstore.add_documents(chunks)
    print(f"Chroma сохранена в {CHROMA_DIR}")

    bm25 = BM25Retriever.from_documents(chunks)
    with open(BM25_PATH, "wb") as file:
        pickle.dump(bm25, file)
    print(f"BM25 сохранён в {BM25_PATH}")

    print("Пример метаданных:", chunks[0].metadata)
    return len(chunks)


def proverka_posle_indeksacii() -> None:
    print("\nПроверка общего поиска")
    print(format_hybrid_search("регулятивная песочница", k=3))
    print("\nПроверка поиска по одному документу")
    print(format_hybrid_search("риски предвзятости", k=2, document_id="doc_01"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Индексация корпуса в Chroma и BM25")
    parser.add_argument("--no-reset", action="store_true", help="Не удалять старые индексы")
    parser.add_argument("--proverka", action="store_true", help="Проверить поиск после индексации")
    args = parser.parse_args()

    count = run_ingest(reset=not args.no_reset)
    print(f"Готово. Проиндексировано фрагментов: {count}")
    if args.proverka:
        proverka_posle_indeksacii()


if __name__ == "__main__":
    main()
