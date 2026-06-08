from __future__ import annotations

import argparse
import sys

from retrieval import corpus_stats_text, format_hybrid_search


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    search = sub.add_parser("search")
    search.add_argument("query")
    search.add_argument("--k", type=int, default=5)
    search.add_argument("--document-id", default=None)
    search.add_argument("--no-rerank", action="store_true", help="Без LLM-реранка, только RRF")

    sub.add_parser("stats")

    args = parser.parse_args()
    if args.cmd == "search":
        text = format_hybrid_search(
            args.query,
            k=args.k,
            document_id=args.document_id,
            rerank=not args.no_rerank,
        )
        sys.stdout.write(text)
    elif args.cmd == "stats":
        sys.stdout.write(corpus_stats_text())


if __name__ == "__main__":
    main()
