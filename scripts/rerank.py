from __future__ import annotations

import re
from typing import Any

from openrouter_client import get_chat_model

# Listwise LLM-реранк в стиле RankGPT: модель видит вопрос и список кандидатов
# и переупорядочивает их по релевантности. Никаких новых зависимостей —
# тот же чат-модель OpenRouter, что и у агента.

_RERANK_SYSTEM = (
    "Ты ранжируешь фрагменты текста по релевантности вопросу. "
    "Верни только номера фрагментов в порядке убывания релевантности, "
    "через запятую, например: 3, 1, 5. Никаких пояснений."
)


def _candidate_block(docs: list[Any], max_chars: int = 300) -> str:
    lines = []
    for idx, doc in enumerate(docs, start=1):
        text = " ".join(doc.page_content.split())
        if len(text) > max_chars:
            text = text[:max_chars] + "..."
        lines.append(f"[{idx}] {text}")
    return "\n".join(lines)


def _parse_order(answer: str, n: int) -> list[int]:
    """Номера из ответа модели → перестановка 1..n. Пропущенные индексы
    дописываем в исходном порядке, чтобы ни один кандидат не потерялся."""
    order: list[int] = []
    for token in re.findall(r"\d+", answer):
        value = int(token)
        if 1 <= value <= n and value not in order:
            order.append(value)
    for value in range(1, n + 1):
        if value not in order:
            order.append(value)
    return order


def llm_rerank(query: str, docs: list[Any], top_k: int) -> list[Any]:
    """Переупорядочить кандидатов LLM-ом и вернуть top_k.
    При любой ошибке (сеть, парсинг) — исходный порядок, поиск не падает."""
    if len(docs) <= 1:
        return docs[:top_k]

    try:
        llm = get_chat_model(temperature=0)
        prompt = (
            f"Вопрос: {query}\n\n"
            f"Фрагменты:\n{_candidate_block(docs)}\n\n"
            "Верни номера фрагментов от самого релевантного к наименее релевантному."
        )
        response = llm.invoke(
            [
                {"role": "system", "content": _RERANK_SYSTEM},
                {"role": "user", "content": prompt},
            ]
        )
        answer = response.content if hasattr(response, "content") else str(response)
        order = _parse_order(str(answer), len(docs))
        reordered = [docs[i - 1] for i in order]
        return reordered[:top_k]
    except Exception:
        return docs[:top_k]
