from __future__ import annotations

import asyncio
import sys

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

from config import MCP_SERVER_SCRIPT, REPO_ROOT


def mcp_server_config() -> dict:
    return {
        "knowledge_base": {
            "transport": "stdio",
            "command": sys.executable,
            "args": [MCP_SERVER_SCRIPT],
            "cwd": str(REPO_ROOT),
        }
    }


def find_tool(tools, name: str):
    for tool in tools:
        if tool.name == name or tool.name.endswith(f"_{name}") or tool.name.endswith(name):
            return tool
    available = ", ".join(t.name for t in tools)
    raise RuntimeError(f"Инструмент MCP «{name}» не найден. Доступны: {available}")


def _extract_text(result) -> str:
    if isinstance(result, str):
        return result
    if isinstance(result, list):
        parts: list[str] = []
        for block in result:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            elif hasattr(block, "text"):
                parts.append(str(block.text))
        if parts:
            return "\n".join(parts)
    return str(result)


async def _call_tool(tool_name: str, payload: dict) -> str:
    client = MultiServerMCPClient(mcp_server_config())
    async with client.session("knowledge_base") as session:
        tools = await load_mcp_tools(session)
        tool = find_tool(tools, tool_name)
        result = await tool.ainvoke(payload)
    return _extract_text(result)


async def call_hybrid_search(query: str, k: int = 5, rerank: bool = True) -> str:
    return await _call_tool("hybrid_search", {"query": query, "k": k, "rerank": rerank})


async def call_search_by_document(
    document_id: str, query: str, k: int = 5, rerank: bool = True
) -> str:
    return await _call_tool(
        "search_by_document",
        {"document_id": document_id, "query": query, "k": k, "rerank": rerank},
    )


def run_async(coro):
    return asyncio.run(coro)
