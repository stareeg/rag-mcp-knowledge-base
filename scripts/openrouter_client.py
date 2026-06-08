from __future__ import annotations

import os
from pathlib import Path

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from config import (
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    OPENROUTER_EMBEDDING_MODEL,
    OPENROUTER_MODEL,
    REPO_ROOT,
)

OPENROUTER_HEADERS = {
    "HTTP-Referer": os.getenv("OPENROUTER_HTTP_REFERER", "https://github.com/hse-industrial-ai-agents"),
    "X-Title": os.getenv("OPENROUTER_APP_TITLE", "protocols-course-homework"),
}


def load_openrouter_api_key() -> str:
    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if key:
        return key

    key_file = os.getenv("OPENROUTER_API_KEY_FILE", str(REPO_ROOT / "secrets" / "openrouter-token.md"))
    path = Path(key_file)
    if path.exists():
        return path.read_text(encoding="utf-8").strip()

    raise RuntimeError(
        f"Не найден ключ OpenRouter. Задай OPENROUTER_API_KEY или положи ключ в {path}"
    )


def get_chat_model(*, temperature: float = 0) -> ChatOpenAI:
    return ChatOpenAI(
        model=OPENROUTER_MODEL,
        api_key=OPENROUTER_API_KEY or load_openrouter_api_key(),
        base_url=OPENROUTER_BASE_URL,
        temperature=temperature,
        default_headers=OPENROUTER_HEADERS,
    )


def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=OPENROUTER_EMBEDDING_MODEL,
        api_key=OPENROUTER_API_KEY or load_openrouter_api_key(),
        base_url=OPENROUTER_BASE_URL,
        default_headers=OPENROUTER_HEADERS,
    )
