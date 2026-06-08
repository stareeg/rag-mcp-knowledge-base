from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
CLI = SCRIPTS_DIR / "retrieval_cli.py"
PYTHON = sys.executable

mcp = FastMCP("knowledge-base")


def _run_cli(args: list[str], timeout: int = 180) -> str:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(
        [PYTHON, str(CLI), *args],
        cwd=str(REPO_ROOT),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
        env=env,
    )
    if proc.returncode != 0:
        err = proc.stderr.strip() or proc.stdout.strip() or f"код {proc.returncode}"
        raise RuntimeError(f"Ошибка retrieval_cli: {err}")
    return proc.stdout


@mcp.tool(
    name="hybrid_search",
    title="Смешанный поиск",
    description=(
        "Поиск по корпусу: BM25 + векторный индекс + RRF, затем LLM-реранк top-N → top-k. "
        "Возвращает фрагменты с метаданными. rerank=False отключает LLM-реранк (только RRF)."
    ),
)
def hybrid_search_tool(query: str, k: int = 5, rerank: bool = True) -> str:
    args = ["search", query, "--k", str(k)]
    if not rerank:
        args.append("--no-rerank")
    return _run_cli(args)


@mcp.tool(
    name="search_by_document",
    title="Поиск в одном документе",
    description="Смешанный поиск с LLM-реранком внутри одного document_id, например doc_02.",
)
def search_by_document_tool(document_id: str, query: str, k: int = 5, rerank: bool = True) -> str:
    args = ["search", query, "--k", str(k), "--document-id", document_id]
    if not rerank:
        args.append("--no-rerank")
    return _run_cli(args)


@mcp.resource(
    "kb://corpus/stats",
    title="Статистика корпуса",
    description="Число фрагментов, список document_id и путей к источникам.",
    mime_type="application/json",
)
def corpus_stats_resource() -> str:
    return _run_cli(["stats"])


if __name__ == "__main__":
    mcp.run(transport="stdio")
