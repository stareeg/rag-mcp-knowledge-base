from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"
PYTHON = sys.executable


def run_script(script: str, *args: str) -> None:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    cmd = [PYTHON, str(SCRIPTS / script), *args]
    subprocess.run(cmd, cwd=ROOT, check=True, env=env)


def main() -> None:
    parser = argparse.ArgumentParser(description="База знаний с поиском и MCP")
    parser.add_argument(
        "command",
        choices=["ingest", "search", "agent", "eval", "all"],
        help="ingest, search, agent, eval или all",
    )
    parser.add_argument("--query", default="регулятивная песочница", help="Текст запроса")
    parser.add_argument("--k", type=int, default=3, help="Сколько фрагментов вернуть")
    parser.add_argument("--document-id", default=None, help="Ограничить поиск одним документом")
    parser.add_argument("--proverka", action="store_true", help="Проверить поиск после индексации")
    args = parser.parse_args()

    if args.command in ("ingest", "all"):
        ingest_args: list[str] = []
        if args.proverka or args.command == "all":
            ingest_args.append("--proverka")
        run_script("ingest.py", *ingest_args)

    if args.command in ("search", "all"):
        search_args = ["--query", args.query, "--k", str(args.k)]
        if args.document_id:
            search_args.extend(["--document-id", args.document_id])
        run_script("search_demo.py", *search_args)

    if args.command in ("agent", "all"):
        run_script("agent_demo.py", "--query", args.query)

    if args.command in ("eval", "all"):
        run_script("run_eval.py", "--k", str(args.k))


if __name__ == "__main__":
    main()
