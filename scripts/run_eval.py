from __future__ import annotations

import argparse
import csv
import re

from config import EVAL_QUERIES_PATH, EVAL_RESULTS_PATH
from mcp_client import call_hybrid_search, run_async
from openrouter_client import get_chat_model

# Судья оценивает релевантность найденных фрагментов вопросу — это второй,
# независимый от правил по document_id, сигнал качества поиска.
_JUDGE_SYSTEM = (
    "Ты оцениваешь, отвечают ли найденные фрагменты на вопрос пользователя. "
    "Первой строкой ответь строго одним словом: релевантно, частично или нерелевантно. "
    "Второй строкой — короткая причина (одно предложение)."
)


def parse_first_hit(result_text: str) -> dict[str, str]:
    match = re.search(
        r"1\. document_id=([^,]+), chunk_id=([^,]+), score=([^,]+), rank=\d+",
        result_text,
    )
    if not match:
        return {"top_document_id": "", "top_chunk_id": "", "top_score": ""}
    return {
        "top_document_id": match.group(1).strip(),
        "top_chunk_id": match.group(2).strip(),
        "top_score": match.group(3).strip(),
    }


def top3_document_ids(result_text: str) -> set[str]:
    ids = re.findall(r"document_id=([^,]+), chunk_id=", result_text)
    return set(ids[:3])


def judge_hit(expected: str, found_ids: set[str], top_doc: str) -> tuple[str, str]:
    expected = expected.strip()
    if expected in {"", "none"}:
        if not found_ids or top_doc == "":
            return "да", "В корпусе нет ответа, пустой результат ожидаем"
        return "нет", "Нашёлся фрагмент на вопрос вне корпуса"

    expected_ids = {part.strip() for part in expected.split(";") if part.strip()}
    if expected_ids & found_ids:
        return "да", "Нужный документ есть в тройке лучших"
    if expected_ids & {top_doc}:
        return "да", "Нужный документ на первом месте"
    return "нет", f"Ждали {expected_ids}, в тройке {found_ids or 'пусто'}"


def _normalize_verdict(text: str) -> str:
    raw = text.strip().lower()
    # «нерелевантно» проверяем первым: «релевантно» — его подстрока.
    for verdict in ("нерелевантно", "частично", "релевантно"):
        if verdict in raw:
            return verdict
    return "нерелевантно"


async def judge_relevance(llm, query: str, result_text: str) -> tuple[str, str]:
    prompt = (
        f"Вопрос: {query}\n\n"
        f"Найденные фрагменты:\n{result_text[:2000]}\n\n"
        "Отвечают ли фрагменты на вопрос?"
    )
    try:
        response = await llm.ainvoke(
            [
                {"role": "system", "content": _JUDGE_SYSTEM},
                {"role": "user", "content": prompt},
            ]
        )
        text = response.content if hasattr(response, "content") else str(response)
    except Exception as exc:  # судья не должен ронять весь прогон
        return "нерелевантно", f"судья недоступен: {exc}"

    lines = [line.strip() for line in str(text).splitlines() if line.strip()]
    verdict = _normalize_verdict(lines[0]) if lines else "нерелевантно"
    reason = lines[1] if len(lines) > 1 else ""
    return verdict, reason


async def evaluate_row(row: dict, k: int, llm) -> dict:
    query = row["query"]
    expected = row.get("expected_document_ids", "")

    # Базовый прогон (только RRF) и финальный (с LLM-реранком) — для дельты hit@3.
    baseline_text = await call_hybrid_search(query, k=k, rerank=False)
    reranked_text = await call_hybrid_search(query, k=k, rerank=True)

    base_first = parse_first_hit(baseline_text)
    base_ids = top3_document_ids(baseline_text)
    baseline_hit, _ = judge_hit(expected, base_ids, base_first["top_document_id"])

    first = parse_first_hit(reranked_text)
    found_ids = top3_document_ids(reranked_text)
    reranked_hit, comment = judge_hit(expected, found_ids, first["top_document_id"])

    llm_verdict, llm_reason = await judge_relevance(llm, query, reranked_text)

    return {
        **row,
        "top_k": str(k),
        "baseline_hit": baseline_hit,
        "reranked_hit": reranked_hit,
        "top_document_id": first["top_document_id"],
        "top_chunk_id": first["top_chunk_id"],
        "top_score": first["top_score"],
        "top3_document_ids": ";".join(sorted(found_ids)),
        "manual_judgement": reranked_hit,
        "eval_comment": comment,
        "llm_judgement": llm_verdict,
        "llm_reason": llm_reason,
        "mcp_result_preview": reranked_text[:1200],
    }


async def run_eval(k: int) -> None:
    with EVAL_QUERIES_PATH.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    llm = get_chat_model(temperature=0)
    results = []
    for row in rows:
        print(f"Запрос [{row['id']}] {row['query'][:60]}")
        results.append(await evaluate_row(row, k=k, llm=llm))

    EVAL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(results[0].keys()) if results else []
    with EVAL_RESULTS_PATH.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    total = len(results)
    base_pass = sum(1 for r in results if r["baseline_hit"] == "да")
    rer_pass = sum(1 for r in results if r["reranked_hit"] == "да")
    answerable = [
        r for r in results
        if r.get("expected_document_ids", "").strip() not in ("", "none")
    ]
    llm_relevant = sum(1 for r in answerable if r["llm_judgement"] == "релевантно")

    print(f"\nРезультаты записаны в {EVAL_RESULTS_PATH}")
    print(f"Правило hit@3:  базовый (только RRF) {base_pass}/{total} → с реранком {rer_pass}/{total}")
    print(f"LLM-судья: «релевантно» {llm_relevant} из {len(answerable)} ответопригодных запросов")


def main() -> None:
    parser = argparse.ArgumentParser(description="Проверка поиска на наборе запросов")
    parser.add_argument("--k", type=int, default=3, help="Сколько фрагментов брать на запрос")
    args = parser.parse_args()
    run_async(run_eval(args.k))


if __name__ == "__main__":
    main()
