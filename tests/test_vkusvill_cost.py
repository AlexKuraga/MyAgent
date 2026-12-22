"""Проверяет арифметику фасованного товара по фактической схеме MCP.

Файл можно запускать напрямую:
    python tests/test_vkusvill_cost.py
из корня проекта, в том числе если путь к файлу передан абсолютным.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# При запуске файла напрямую sys.path[0] указывает на каталог tests,
# а не обязательно на корень проекта. Добавляем корень явно.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.vkusvill import calculate_vkusvill_purchase


def run_test(
    *,
    product_name: str,
    price_current: float,
    currency: str,
    sales_unit: str,
    required_quantity: float,
    required_unit: str,
    package_weight_value: float | None = None,
    package_weight_unit: str | None = None,
):
    """Вызвать LangChain tool с тестовыми данными."""
    payload = {
        "product_name": product_name,
        "price_current": price_current,
        "currency": currency,
        "sales_unit": sales_unit,
        "required_quantity": required_quantity,
        "required_unit": required_unit,
        "package_weight_value": package_weight_value,
        "package_weight_unit": package_weight_unit,
    }
    # Убираем null-поля для совместимости с разными версиями Pydantic.
    payload = {key: value for key, value in payload.items() if value is not None}
    return calculate_vkusvill_purchase.invoke(payload)


def main() -> None:
    result = run_test(
        product_name="Молоко детское 3,2% (пример схемы, не рекомендация)",
        price_current=48,
        currency="RUB",
        sales_unit="шт",
        required_quantity=300,
        required_unit="г",
        package_weight_value=0.2,
        package_weight_unit="кг",
    )
    data = json.loads(result)

    assert data["packages_to_buy"] == 2, data
    assert data["line_total"] == 96, data
    print(
        "OK: 300 г при фасовке 200 г и цене 48 ₽ "
        "-> 2 упаковки, 96 ₽."
    )

    incompatible = run_test(
        product_name="Молоко",
        price_current=48,
        currency="RUB",
        sales_unit="шт",
        required_quantity=300,
        required_unit="мл",
        package_weight_value=0.2,
        package_weight_unit="кг",
    )
    assert "Расчёт не выполнен" in incompatible, incompatible
    print("OK: кг не приравниваются автоматически к мл.")

    print(f"Корень проекта: {PROJECT_ROOT}")


if __name__ == "__main__":
    main()
