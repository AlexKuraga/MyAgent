"""Инструменты для хранения продуктов, которые есть у пользователя дома.

Список сохраняется в data/available_ingredients.json между запусками.
Количество и единицы измерения можно указывать в одной строке:
"курица — 500 г", "яйца — 4 шт.".
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from langchain_core.tools import tool

PROJECT_DIR = Path(__file__).resolve().parents[1]
PANTRY_FILE = PROJECT_DIR / "data" / "available_ingredients.json"


def _normalize_ingredients(ingredients: list[str]) -> list[str]:
    """Проверяет и нормализует список продуктов."""
    if not isinstance(ingredients, list):
        raise TypeError("Список продуктов должен быть передан в виде списка строк.")

    normalized: list[str] = []
    seen: set[str] = set()
    for item in ingredients:
        if not isinstance(item, str):
            raise TypeError("Каждый продукт должен быть строкой.")
        value = " ".join(item.split()).strip()
        if not value:
            continue
        if len(value) > 200:
            raise ValueError(f"Слишком длинное название продукта: {value[:50]!r}")
        key = value.casefold()
        if key not in seen:
            normalized.append(value)
            seen.add(key)

    if len(normalized) > 200:
        raise ValueError("Можно сохранить не более 200 позиций.")
    return normalized


def _read_ingredients() -> list[str]:
    """Читает сохранённый список продуктов."""
    if not PANTRY_FILE.exists():
        return []
    try:
        data = json.loads(PANTRY_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Не удалось прочитать список продуктов из {PANTRY_FILE}: {error}") from error

    if not isinstance(data, dict) or not isinstance(data.get("ingredients"), list):
        raise RuntimeError(
            f"Файл {PANTRY_FILE} имеет неверный формат. Исправь его или удали, чтобы создать новый список."
        )
    return _normalize_ingredients(data["ingredients"])


def _write_ingredients(ingredients: list[str]) -> None:
    """Сохраняет список атомарной заменой JSON-файла."""
    PANTRY_FILE.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "ingredients": ingredients,
        "updated_at": datetime.now().astimezone().isoformat(),
    }
    temporary_file = PANTRY_FILE.with_suffix(".json.tmp")
    try:
        temporary_file.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary_file.replace(PANTRY_FILE)
    except OSError as error:
        raise RuntimeError(f"Не удалось сохранить список продуктов в {PANTRY_FILE}: {error}") from error


@tool
def get_available_ingredients() -> list[str]:
    """Получить сохранённый список продуктов пользователя с количествами.

    Если пользователь ещё не сообщал продукты, вернётся пустой список.
    """
    return _read_ingredients()


@tool
def save_available_ingredients(ingredients: list[str]) -> str:
    """Сохранить полный актуальный список продуктов пользователя.

    Один продукт на строку. Сохраняй количества и единицы, например:
    "курица — 500 г", "молоко — 1 л", "яйца — 4 шт.". Инструмент заменяет
    предыдущий список целиком; пустой список очищает запасы.
    """
    normalized = _normalize_ingredients(ingredients)
    _write_ingredients(normalized)
    if not normalized:
        return "Список продуктов очищен."
    return f"Сохранено продуктов: {len(normalized)}. Список доступен для подбора рецептов."
