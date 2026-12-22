"""Проверка публичного MCP-сервера ВкусВилла и вывод схем инструментов."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fastmcp import Client


MCP_URL = "https://mcp.vkusvill.ru/mcp"


def to_jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(by_alias=True, exclude_none=True)
    if hasattr(value, "dict"):
        return value.dict()
    if isinstance(value, dict):
        return {key: to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    return value


async def main() -> None:
    print(f"Подключение к {MCP_URL} ...", flush=True)

    async with Client(MCP_URL) as client:
        tools = await client.list_tools()

    if not tools:
        print("Сервер подключён, но список инструментов пуст.")
        return

    print(f"Найдено инструментов: {len(tools)}")

    for item in tools:
        data = to_jsonable(item)
        print("\\n" + "=" * 72)
        print(f"Инструмент: {getattr(item, 'name', '<без имени>')}")
        print(json.dumps(data, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    asyncio.run(main())
