"""Проверяет реальный вызов поиска товаров через LangChain-обёртку MCP."""

import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.vkusvill import vkusvill_products_search


async def main() -> None:
    result = await vkusvill_products_search.ainvoke(
        {
            "q": "молоко",
            "page": 1,
            "limit": 5,
            "sort": "price_asc",
            "mode": "custom",
            "fields": [
                "id",
                "name",
                "price",
                "unit",
                "weight",
                "url",
                "properties",
                "available_quantity",
            ],
        }
    )
    print(result)


if __name__ == "__main__":
    asyncio.run(main())
