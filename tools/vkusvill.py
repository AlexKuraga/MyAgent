"""Асинхронные LangChain-инструменты для официального MCP ВкусВилла.

Используется FastMCP Client — тот же клиент, которым проверялось подключение
к https://mcp.vkusvill.ru/mcp. Каждый вызов открывает и закрывает свою HTTP-сессию.
"""

from __future__ import annotations

import json
from typing import Any, Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field

VKUSVILL_MCP_URL = "https://mcp.vkusvill.ru/mcp"

DEFAULT_PRODUCT_FIELDS = [
    "id", "name", "description", "price", "unit", "weight", "url",
    "properties", "available_quantity", "rating", "category",
]


def _to_jsonable(value: Any) -> Any:
    """Преобразует результат FastMCP в структуру, сериализуемую в JSON."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump(by_alias=True, exclude_none=True)
    if hasattr(value, "dict") and callable(value.dict):
        return value.dict()
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if hasattr(value, "__dict__"):
        return {
            str(key): _to_jsonable(item)
            for key, item in vars(value).items()
            if not str(key).startswith("_")
        }
    return str(value)


def _format_mcp_result(result: Any) -> str:
    """Возвращает модели структурированные данные или текстовые блоки MCP."""
    is_error = bool(
        getattr(result, "is_error", False)
        or getattr(result, "isError", False)
    )
    if is_error:
        blocks = getattr(result, "content", None) or []
        messages = [
            str(getattr(block, "text", ""))
            for block in blocks
            if getattr(block, "text", None)
        ]
        raise RuntimeError(
            "Сервер ВкусВилла вернул ошибку: "
            + ("; ".join(messages) if messages else "неизвестная ошибка")
        )

    data = getattr(result, "data", None)
    if data is not None:
        payload = _to_jsonable(data)
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except json.JSONDecodeError:
                return payload
        return json.dumps(payload, ensure_ascii=False, indent=2, default=str)

    structured = getattr(result, "structured_content", None)
    if structured is not None:
        return json.dumps(
            _to_jsonable(structured), ensure_ascii=False, indent=2, default=str
        )

    blocks = getattr(result, "content", None) or []
    texts = [
        str(getattr(block, "text", ""))
        for block in blocks
        if getattr(block, "text", None)
    ]
    if texts:
        return "\n".join(texts)
    return json.dumps(_to_jsonable(result), ensure_ascii=False, indent=2, default=str)


async def _call_vkusvill(tool_name: str, arguments: dict[str, Any]) -> str:
    """Вызывает один инструмент официального MCP-сервера."""
    try:
        # Локальный импорт даёт понятную ошибку, если FastMCP не установлен.
        from fastmcp import Client
    except ImportError as error:
        raise RuntimeError(
            "Для подключения к MCP ВкусВилла установи FastMCP: pip install fastmcp"
        ) from error

    try:
        async with Client(VKUSVILL_MCP_URL) as client:
            result = await client.call_tool(tool_name, arguments, timeout=30.0)
        return _format_mcp_result(result)
    except Exception as error:
        raise RuntimeError(
            f"Не удалось выполнить {tool_name} через MCP ВкусВилла: {error}"
        ) from error


@tool
async def vkusvill_products_search(
    q: str,
    page: int = 1,
    limit: int = 10,
    sort: Literal["popularity", "rating", "price_asc", "price_desc", "new"] = "price_asc",
    category_id: int = 0,
    vvonly: int = 0,
    mode: Literal["full", "short", "custom"] = "custom",
    fields: list[str] | None = None,
) -> str:
    """Найти товары ВкусВилл по названию ингредиента или продукта.

    Для списка покупок обычно ищи отдельный ингредиент за вызов. По умолчанию
    сортируй по цене и запрашивай ID, название, цену, вес, единицу, состав, URL,
    рейтинг и доступное количество. Наличие может требовать авторизации.
    """
    query = " ".join(q.split()).strip()
    if not query:
        raise ValueError("Поисковый запрос q не должен быть пустым.")
    if not 1 <= page <= 99999:
        raise ValueError("page должен быть в диапазоне от 1 до 99999.")
    if not 1 <= limit <= 10:
        raise ValueError("limit должен быть в диапазоне от 1 до 10.")
    if vvonly not in (0, 1):
        raise ValueError("vvonly должен быть равен 0 или 1.")

    requested_fields = fields or DEFAULT_PRODUCT_FIELDS
    allowed_fields = {
        "id", "name", "slug", "description", "price", "available_quantity",
        "unit", "weight", "rating", "url", "images", "category", "properties",
    }
    invalid_fields = sorted(set(requested_fields) - allowed_fields)
    if invalid_fields:
        raise ValueError(f"Недопустимые поля товара: {', '.join(invalid_fields)}")

    arguments: dict[str, Any] = {
        "q": query,
        "page": page,
        "limit": limit,
        "sort": sort,
        "category_id": category_id,
        "vvonly": vvonly,
        "mode": mode,
    }
    if mode == "custom":
        arguments["fields"] = requested_fields
    return await _call_vkusvill("vkusvill_products_search", arguments)


@tool
async def vkusvill_product_details(id: int) -> str:
    """Получить подробную карточку товара по ID из поиска: состав, КБЖУ, вес и цену."""
    if id <= 0:
        raise ValueError("ID товара должен быть положительным.")
    return await _call_vkusvill("vkusvill_product_details", {"id": id})


@tool
async def vkusvill_product_analogs(id: int) -> str:
    """Найти аналоги товара по ID из результата поиска ВкусВилла."""
    if id <= 0:
        raise ValueError("ID товара должен быть положительным.")
    return await _call_vkusvill("vkusvill_product_analogs", {"id": id})


class VkusvillCartProduct(BaseModel):
    """Позиция для формирования ссылки на корзину."""

    id: int = Field(gt=0, description="ID товара из результата поиска ВкусВилл")
    q: float = Field(gt=0, le=40, description="Количество в формате, поддерживаемом сервером")


class VkusvillCartInput(BaseModel):
    """Входные данные для создания ссылки на корзину."""

    products: list[VkusvillCartProduct] = Field(
        min_length=1,
        max_length=100,
        description="Список товаров: для каждого обязательны id и q",
    )


@tool(args_schema=VkusvillCartInput)
async def vkusvill_cart_link_create(
    products: list[VkusvillCartProduct],
) -> str:
    """Создать ссылку на корзину по ID товаров и количеству.

    Вызывай только если пользователь явно попросил ссылку или согласился.
    Этот инструмент создаёт ссылку, но не оформляет заказ и не выполняет оплату.
    Не угадывай единицы и смысл параметра q.
    """
    if not 1 <= len(products) <= 100:
        raise ValueError("Корзина должна содержать от 1 до 100 товаров.")

    payload = []
    for item in products:
        if isinstance(item, VkusvillCartProduct):
            payload.append({"id": item.id, "q": item.q})
        else:
            payload.append({"id": int(item["id"]), "q": float(item["q"])})

    return await _call_vkusvill(
        "vkusvill_cart_link_create",
        {"products": payload},
    )


@tool
def calculate_vkusvill_purchase(
    product_name: str,
    price_current: float,
    currency: str,
    sales_unit: str,
    required_quantity: float,
    required_unit: str,
    package_weight_value: float | None = None,
    package_weight_unit: str | None = None,
) -> str:
    """Точно рассчитать количество упаковок и стоимость покупки по данным MCP.

    Для подтверждённого случая `sales_unit="шт"` и фасованного товара
    использует `price.current` как цену одной штуки/упаковки, а `weight.value`
    и `weight.unit` как массу/объём одной упаковки. Автоматически переводит
    только г<->кг и мл<->л. Не смешивает массу и объём и не угадывает цену
    за килограмм/литр.
    """
    from decimal import Decimal, InvalidOperation, ROUND_CEILING

    try:
        price = Decimal(str(price_current))
        required = Decimal(str(required_quantity))
    except InvalidOperation as error:
        raise ValueError("Цена и требуемое количество должны быть числами.") from error

    if not product_name.strip():
        raise ValueError("Название товара не должно быть пустым.")
    if not price.is_finite() or price < 0:
        raise ValueError("price_current должен быть неотрицательным числом.")
    if not required.is_finite() or required <= 0:
        raise ValueError("required_quantity должен быть положительным числом.")

    currency = currency.strip().upper()
    sales_unit = sales_unit.strip().lower()
    required_unit = required_unit.strip().lower()

    if sales_unit not in {"шт", "шт.", "штука", "штуки", "штук"}:
        return (
            "Расчёт не выполнен: в текущей реализации подтверждён только товар, "
            "продаваемый поштучно (unit='шт'). Нельзя без проверки трактовать "
            "цену как цену за кг, л или другую единицу."
        )

    if required_unit in {"шт", "шт.", "штука", "штуки", "штук"}:
        return (
            "Расчёт не выполнен: рецепт указывает количество в штуках, а сервер "
            "не сообщает, сколько штук содержится в одной продаваемой единице. "
            "Не считай одну упаковку одной штукой без подтверждения фасовки."
        )
    else:
        if package_weight_value is None or package_weight_unit is None:
            return "Расчёт не выполнен: сервер не вернул вес/объём одной упаковки."
        try:
            package_weight = Decimal(str(package_weight_value))
        except InvalidOperation:
            return "Расчёт не выполнен: вес/объём упаковки некорректен."
        if not package_weight.is_finite() or package_weight <= 0:
            return "Расчёт не выполнен: вес/объём упаковки некорректен."

        package_unit = package_weight_unit.strip().lower()
        conversions = {
            "kg": ("mass", 1.0),
            "кг": ("mass", 1.0),
            "g": ("mass", 0.001),
            "г": ("mass", 0.001),
            "гр": ("mass", 0.001),
            "l": ("volume", 1.0),
            "л": ("volume", 1.0),
            "ml": ("volume", 0.001),
            "мл": ("volume", 0.001),
        }
        if package_unit not in conversions or required_unit not in conversions:
            return (
                "Расчёт не выполнен: единицы измерения упаковки и рецепта "
                "не удалось однозначно сопоставить."
            )
        package_dimension, package_factor = conversions[package_unit]
        required_dimension, required_factor = conversions[required_unit]
        if package_dimension != required_dimension:
            return (
                f"Расчёт не выполнен: рецепт требует {required_unit}, "
                f"а сервер указал фасовку в {package_weight_unit}. "
                "Массу нельзя автоматически приравнивать к объёму."
            )

        package_base = package_weight * Decimal(str(package_factor))
        required_base = required * Decimal(str(required_factor))
        pack_count = int((required_base / package_base).to_integral_value(rounding=ROUND_CEILING))
        required_display = f"{required_quantity:g} {required_unit}"
        package_display = f"{package_weight_value:g} {package_weight_unit}"

    total = (Decimal(pack_count) * price).quantize(Decimal("0.01"))
    result = {
        "ok": True,
        "product": product_name,
        "required_quantity": required_display,
        "sales_unit": sales_unit,
        "package_quantity": package_display,
        "packages_to_buy": pack_count,
        "price_per_sales_unit": float(price),
        "line_total": float(total),
        "currency": currency or "UNKNOWN",
        "calculation_basis": (
            "price.current интерпретирован как цена одной продаваемой единицы "
            "при unit='шт'; фасовка взята из weight.value/weight.unit; "
            "число упаковок округлено вверх. Масса и объём не смешиваются."
        ),
    }
    return json.dumps(result, ensure_ascii=False, indent=2)
