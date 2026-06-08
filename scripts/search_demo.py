from __future__ import annotations

import argparse

from mcp_client import call_hybrid_search, call_search_by_document, run_async
from retrieval import corpus_stats_text


async def pokazat_poisk(query: str, k: int, document_id: str | None) -> None:
    print("Поиск через MCP\n")
    if document_id:
        result = await call_search_by_document(document_id, query, k=k)
        tool_name = "search_by_document"
    else:
        result = await call_hybrid_search(query, k=k)
        tool_name = "hybrid_search"

    print(f"Инструмент: {tool_name}\n")
    print(result)
    print("\nСтатистика корпуса\n")
    print(corpus_stats_text())


def main() -> None:
    parser = argparse.ArgumentParser(description="Ручной вызов поиска через MCP")
    parser.add_argument("--query", required=True, help="Текст запроса")
    parser.add_argument("--k", type=int, default=3, help="Сколько фрагментов вернуть")
    parser.add_argument("--document-id", default=None, help="Искать только в одном документе")
    args = parser.parse_args()

    run_async(pokazat_poisk(args.query, args.k, args.document_id))


if __name__ == "__main__":
    main()
