from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent

load_dotenv(REPO_ROOT / ".env")

DATASETS_DIR = Path(os.getenv("DATASETS_DIR", REPO_ROOT / "datasets"))
if not DATASETS_DIR.is_absolute():
    DATASETS_DIR = (REPO_ROOT / DATASETS_DIR).resolve()

DATA_DIR = Path(os.getenv("DATA_DIR", REPO_ROOT / "data"))
if not DATA_DIR.is_absolute():
    DATA_DIR = (REPO_ROOT / DATA_DIR).resolve()

CORPUS_DIR = Path(os.getenv("CORPUS_DIR", DATASETS_DIR / "corpus"))
if not CORPUS_DIR.is_absolute():
    CORPUS_DIR = (REPO_ROOT / CORPUS_DIR).resolve()

CHROMA_DIR = Path(os.getenv("CHROMA_PERSIST_DIR", DATA_DIR / "chroma_db"))
if not CHROMA_DIR.is_absolute():
    CHROMA_DIR = (REPO_ROOT / CHROMA_DIR).resolve()

BM25_PATH = Path(os.getenv("BM25_INDEX_PATH", DATA_DIR / "bm25_index.pkl"))
if not BM25_PATH.is_absolute():
    BM25_PATH = (REPO_ROOT / BM25_PATH).resolve()

EVAL_QUERIES_PATH = Path(os.getenv("EVAL_QUERIES_PATH", DATASETS_DIR / "eval_queries.csv"))
if not EVAL_QUERIES_PATH.is_absolute():
    EVAL_QUERIES_PATH = (REPO_ROOT / EVAL_QUERIES_PATH).resolve()

EVAL_RESULTS_PATH = Path(os.getenv("EVAL_RESULTS_PATH", DATASETS_DIR / "eval_results.csv"))
if not EVAL_RESULTS_PATH.is_absolute():
    EVAL_RESULTS_PATH = (REPO_ROOT / EVAL_RESULTS_PATH).resolve()

COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "homework_kb")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
OPENROUTER_API_KEY_FILE = os.getenv(
    "OPENROUTER_API_KEY_FILE",
    str(REPO_ROOT / "secrets" / "openrouter-token.md"),
)
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
OPENROUTER_EMBEDDING_MODEL = os.getenv("OPENROUTER_EMBEDDING_MODEL", "openai/text-embedding-3-small")

MCP_SERVER_SCRIPT = str(SCRIPTS_DIR / "mcp_kb_server.py")
