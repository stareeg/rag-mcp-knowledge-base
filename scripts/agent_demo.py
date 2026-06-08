from __future__ import annotations

import argparse
import asyncio
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

from mcp_client import mcp_server_config
from openrouter_client import get_chat_model, load_openrouter_api_key

SYSTEM_PROMPT = """Ты помощник по поиску в базе знаний про регулирование ИИ.

Инструменты:
- hybrid_search(query, k) — поиск по всему корпусу;
- search_by_document(document_id, query, k) — если вопрос про конкретный doc_XX.

Правила ответа:
1. Сначала вызови инструмент. Отвечай только по найденным фрагментам, ничего не выдумывай.
2. Дай короткий ответ на вопрос своими словами.
3. После каждого утверждения ставь ссылку на источник в формате [chunk_id], например [doc_02_chunk_001].
4. В конце выведи блок «Источники:» — список использованных document_id, chunk_id и путь source.
5. Если релевантных фрагментов нет, прямо скажи об этом и не приводи источники."""


async def run_agent(query: str) -> str:
    load_openrouter_api_key()
    client = MultiServerMCPClient(mcp_server_config())

    async with client.session("knowledge_base") as session:
        tools = await load_mcp_tools(session)
        llm = get_chat_model(temperature=0)
        agent = create_agent(model=llm, tools=tools, system_prompt=SYSTEM_PROMPT)
        result = await agent.ainvoke({"messages": [HumanMessage(content=query)]})

    messages = result.get("messages", [])
    if not messages:
        return str(result)
    last = messages[-1]
    return last.content if hasattr(last, "content") else str(last)


def main() -> None:
    parser = argparse.ArgumentParser(description="Агент с инструментами MCP")
    parser.add_argument("--query", required=True, help="Вопрос пользователя")
    args = parser.parse_args()

    answer = asyncio.run(run_agent(args.query))
    print("Ответ агента\n")
    print(answer)


if __name__ == "__main__":
    main()
