"""Семантический поиск рецептов в LanceDB с получением исходников из SQLite."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Any

from recipe_database import DATA_DIR, LANCE_DB_DIR, RecipeDatabase

COLLECTION_NAME = "unitools_recipes_v1"
DEFAULT_MODEL = os.getenv("RECIPE_EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
DATASET_INFO_PATH = DATA_DIR / "recipe_dataset_info.json"


class RecipeIndexNotReady(RuntimeError):
    """Векторный индекс или локальная таблица рецептов ещё не созданы/не согласованы."""


class RecipeRetriever:
    def __init__(self) -> None:
        if not LANCE_DB_DIR.is_dir() or not DATASET_INFO_PATH.is_file():
            raise RecipeIndexNotReady(
                "Локальная база рецептов ещё не создана. Сначала выполни `python recipe_indexer.py`."
            )

        try:
            info = json.loads(DATASET_INFO_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise RecipeIndexNotReady(f"Не удалось прочитать конфигурацию RAG-индекса: {error}") from error

        table_name = str(info.get("tableName") or "")
        model_name = str(info.get("embeddingModel") or "")
        generation_id = str(info.get("generationId") or "")
        expected_count = info.get("recipeCount")
        if not table_name or not model_name or not generation_id:
            raise RecipeIndexNotReady(
                "В recipe_dataset_info.json отсутствуют tableName, embeddingModel или generationId. "
                "Повтори индексацию."
            )

        try:
            import lancedb
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RecipeIndexNotReady(
                "Не установлены зависимости RAG. Выполни `pip install lancedb sentence-transformers`."
            ) from error

        self.db = lancedb.connect(str(LANCE_DB_DIR))
        try:
            self.table = self.db.open_table(table_name)
        except Exception as error:
            raise RecipeIndexNotReady(
                f"Таблица LanceDB `{table_name}` не найдена. Повтори `python recipe_indexer.py`."
            ) from error

        self.database = RecipeDatabase()
        state = self.database.get_index_state()
        if not state:
            raise RecipeIndexNotReady("В SQLite отсутствует состояние RAG-индекса. Повтори индексацию.")
        if state["generation_id"] != generation_id or state["table_name"] != table_name:
            raise RecipeIndexNotReady(
                "SQLite и LanceDB относятся к разным поколениям индекса. "
                "Для предотвращения выдачи неверных рецептов повтори `python recipe_indexer.py`."
            )
        if state["embedding_model"] != model_name:
            raise RecipeIndexNotReady(
                "Конфигурация embedding-модели в SQLite и JSON не совпадает. Повтори индексацию."
            )

        row_count = self.table.count_rows()
        sqlite_count = self.database.count()
        if row_count == 0 or row_count != sqlite_count or row_count != expected_count:
            raise RecipeIndexNotReady(
                "Количество рецептов в LanceDB, SQLite и конфигурации не совпадает. "
                "Повтори индексацию."
            )

        self.model_name = model_name
        self.model = SentenceTransformer(self.model_name, device="cpu")

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        cleaned_query = query.strip()
        if not cleaned_query:
            return []

        limit = max(1, min(int(top_k), 5))
        query_embedding = self.model.encode(
            [f"query: {cleaned_query}"],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )[0].tolist()

        results = (
            self.table.search(query_embedding)
            .metric("cosine")
            .limit(limit)
            .to_list()
        )
        ids = [str(row.get("id") or "") for row in results if row.get("id")]
        recipes = self.database.get_many(ids)
        recipe_by_slug = {str(recipe.get("slug") or ""): recipe for recipe in recipes}

        ordered: list[dict[str, Any]] = []
        for row in results:
            slug = str(row.get("id") or "")
            recipe = recipe_by_slug.get(slug)
            if recipe is None:
                # Не возвращаем неполную выдачу, если векторная запись не имеет SQLite-источника.
                raise RecipeIndexNotReady(
                    f"Для рецепта `{slug}` нет исходной записи в SQLite. Повтори индексацию."
                )
            recipe["_retrieval_distance"] = float(row.get("_distance", 0.0))
            ordered.append(recipe)
        return ordered


UNIT_LABELS = {
    "g": "г", "kg": "кг", "ml": "мл", "l": "л", "piece": "шт.",
    "tsp": "ч. л.", "tbsp": "ст. л.", "cup": "стакан", "pinch": "щепотка",
    "clove": "зубчик", "sprig": "веточка", "slice": "ломтик", "toTaste": "по вкусу",
}
CATEGORY_LABELS = {
    "main": "основное блюдо", "breakfast": "завтрак", "dessert": "десерт",
    "drink": "напиток", "salad": "салат", "sauce": "соус", "side": "гарнир",
    "snack": "закуска", "soup": "суп", "bread": "выпечка / хлеб",
}
DIFFICULTY_LABELS = {"easy": "лёгкая", "medium": "средняя", "hard": "сложная"}
DIET_LABELS = {
    "vegetarian": "вегетарианское", "vegan": "веганское",
    "gluten-free": "без глютена", "pescatarian": "пескетарианское",
}


def _fmt_number(value: Any) -> str:
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value).replace(".", ",")


def _localized(value: Any, language: str = "ru") -> str:
    if isinstance(value, dict):
        selected = value.get(language) or value.get("en") or value.get("ru")
        return str(selected).strip() if selected is not None else ""
    return str(value).strip() if value is not None else ""


def _format_ingredient(ingredient: dict[str, Any]) -> str:
    name = _localized(ingredient.get("name")) or "Ингредиент без названия"
    quantity = ingredient.get("quantity")
    unit = str(ingredient.get("unit") or "")
    if quantity is None:
        amount = UNIT_LABELS.get(unit, "по вкусу")
    else:
        amount = f"{_fmt_number(quantity)} {UNIT_LABELS.get(unit, unit)}".strip()
    note = _localized(ingredient.get("note"))
    line = f"- {name} — {amount}"
    if note:
        line += f" ({note})"
    return line


def format_recipe(recipe: dict[str, Any], number: int) -> str:
    names = recipe.get("name") or {}
    nutrition = recipe.get("nutritionPerServing") or {}
    meta = recipe.get("_db_meta") or {}
    title = _localized(names) or str(recipe.get("slug") or "Без названия")
    english_title = _localized(names, "en")
    summary = _localized(recipe.get("summary"))
    category = CATEGORY_LABELS.get(str(recipe.get("category")), str(recipe.get("category") or "не указана"))
    difficulty = DIFFICULTY_LABELS.get(str(recipe.get("difficulty")), str(recipe.get("difficulty") or "не указана"))
    diets = [DIET_LABELS.get(str(value), str(value)) for value in (recipe.get("diets") or [])]

    lines = [f"РЕЦЕПТ {number}: {title}"]
    if english_title and english_title.casefold() != title.casefold():
        lines.append(f"Название на английском: {english_title}")
    if summary:
        lines.append(f"Описание: {summary}")
    if meta.get("country_name_ru"):
        lines.append(f"Страна: {meta['country_name_ru']}")
    if meta.get("cuisine_ru"):
        lines.append(f"Кухня: {meta['cuisine_ru']}")
    lines.append(
        f"Категория: {category}; сложность: {difficulty}; "
        f"базовое количество порций: {recipe.get('baseServings', 'не указано')}."
    )
    if diets:
        lines.append("Диетические теги набора данных: " + ", ".join(diets) + ".")

    prep, cook = recipe.get("prepMinutes"), recipe.get("cookMinutes")
    if prep is not None or cook is not None:
        total = prep + cook if isinstance(prep, (int, float)) and isinstance(cook, (int, float)) else None
        time_line = (
            f"Время: подготовка — {prep if prep is not None else 'н/д'} мин.; "
            f"приготовление — {cook if cook is not None else 'н/д'} мин."
        )
        if total is not None:
            time_line += f"; всего — {int(total)} мин."
        lines.append(time_line)

    lines.append("Ингредиенты:")
    ingredients = recipe.get("ingredients") or []
    lines.extend(_format_ingredient(item) for item in ingredients if isinstance(item, dict))

    lines.append("Этапы приготовления:")
    for index, step in enumerate(recipe.get("steps") or [], start=1):
        if not isinstance(step, dict):
            continue
        step_text = _localized(step.get("text"))
        if step_text:
            minutes = step.get("minutes")
            suffix = f" (около {minutes} мин.)" if minutes is not None else ""
            lines.append(f"{index}. {step_text}{suffix}")

    if nutrition:
        parts = []
        if nutrition.get("calories") is not None:
            parts.append(f"{nutrition['calories']} ккал")
        if nutrition.get("protein") is not None:
            parts.append(f"белки {nutrition['protein']} г")
        if nutrition.get("fat") is not None:
            parts.append(f"жиры {nutrition['fat']} г")
        if nutrition.get("carbs") is not None:
            parts.append(f"углеводы {nutrition['carbs']} г")
        if parts:
            lines.append("Пищевая ценность на одну порцию (по данным набора): " + ", ".join(parts) + ".")

    # Версия и лицензия выводятся из метаданных исходного набора, а не дублируются в коде.
    dataset_info = _load_dataset_info()
    source_name = dataset_info.get("name", "UniTools World Recipes")
    source_version = dataset_info.get("version")
    source_line = f"Источник: {source_name}"
    if source_version:
        source_line += f", версия {source_version}"
    lines.append(source_line + ".")
    if dataset_info.get("homepage"):
        lines.append(f"Страница набора данных: {dataset_info['homepage']}")
    if dataset_info.get("license"):
        license_line = f"Лицензия набора данных: {dataset_info['license']}"
        if dataset_info.get("licenseUrl"):
            license_line += f" ({dataset_info['licenseUrl']})"
        lines.append(license_line + ".")
    if dataset_info.get("attribution"):
        lines.append(f"Атрибуция: {dataset_info['attribution']}")
    return "\n".join(lines)


def _load_dataset_info() -> dict[str, Any]:
    try:
        return json.loads(DATASET_INFO_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


@lru_cache(maxsize=1)
def get_recipe_retriever() -> RecipeRetriever:
    return RecipeRetriever()


def find_recipes(query: str, top_k: int = 3) -> str:
    """Python-функция для семантического поиска в локальной базе рецептов."""
    retriever = get_recipe_retriever()
    recipes = retriever.search(query, top_k=top_k)
    if not recipes:
        return (
            "В локальной базе не найдено подходящих записей. Не придумывай рецепт. "
            "Можно уточнить формулировку или сообщить, что в текущем наборе такого рецепта нет."
        )
    return "\n\n".join(format_recipe(recipe, index) for index, recipe in enumerate(recipes, start=1))
