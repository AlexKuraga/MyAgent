"""Однократная индексация JSON-рецептов в LanceDB + SQLite.

Запуск из корня проекта:
    python recipe_indexer.py
    python recipe_indexer.py --source data/unitools-recipes-v1.json
    python recipe_indexer.py --model intfloat/multilingual-e5-small
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any

from recipe_database import DATA_DIR, LANCE_DB_DIR, RecipeDatabase

DEFAULT_MODEL = os.getenv("RECIPE_EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
COLLECTION_NAME = "unitools_recipes_v1"
BATCH_SIZE = 64

CATEGORY_RU = {
    "main": "основное блюдо", "breakfast": "завтрак", "dessert": "десерт",
    "drink": "напиток", "salad": "салат", "sauce": "соус", "side": "гарнир",
    "snack": "закуска", "soup": "суп", "bread": "выпечка, хлеб",
}
DIFFICULTY_RU = {"easy": "лёгкий", "medium": "средний", "hard": "сложный"}
DIET_RU = {
    "vegetarian": "вегетарианское", "vegan": "веганское",
    "gluten-free": "без глютена", "pescatarian": "пескетарианское",
}
UNIT_RU = {
    "g": "г", "kg": "кг", "ml": "мл", "l": "л", "piece": "шт.",
    "tsp": "ч. л.", "tbsp": "ст. л.", "cup": "стакан", "pinch": "щепотка",
    "clove": "зубчик", "sprig": "веточка", "slice": "ломтик", "toTaste": "по вкусу",
}


def localized(value: Any, language: str = "ru") -> str:
    if isinstance(value, dict):
        selected = value.get(language) or value.get("en") or value.get("ru")
        return str(selected).strip() if selected is not None else ""
    return str(value).strip() if value is not None else ""


def quantity_text(quantity: Any, unit: Any) -> str:
    if quantity is None:
        return UNIT_RU.get(str(unit), "по вкусу")
    if isinstance(quantity, float) and quantity.is_integer():
        quantity = int(quantity)
    amount = str(quantity).replace(".", ",")
    unit_text = UNIT_RU.get(str(unit), str(unit or ""))
    return f"{amount} {unit_text}".strip()


def build_search_document(
    recipe: dict[str, Any], countries_by_code: dict[str, dict[str, Any]]
) -> str:
    """Формирует русскоязычный документ для семантического поиска."""
    names = recipe.get("name") or {}
    summary = recipe.get("summary") or {}
    country = countries_by_code.get(str(recipe.get("country")), {})
    category = str(recipe.get("category") or "")
    difficulty = str(recipe.get("difficulty") or "")
    diets = recipe.get("diets") or []

    parts = [
        f"Название: {localized(names)}",
        f"Название на английском: {localized(names, 'en')}",
        f"Оригинальное название: {localized(recipe.get('nativeName'))}",
        f"Описание: {localized(summary)}",
        f"Кухня: {localized(country.get('cuisine'))}",
        f"Страна: {localized(country.get('name'))}",
        f"Категория: {CATEGORY_RU.get(category, category)}",
        f"Сложность: {DIFFICULTY_RU.get(difficulty, difficulty)}",
        "Диетические характеристики: " + ", ".join(
            DIET_RU.get(str(tag), str(tag)) for tag in diets
        ),
    ]

    ingredients_text: list[str] = []
    for ingredient in recipe.get("ingredients") or []:
        if not isinstance(ingredient, dict):
            continue
        ingredient_name = localized(ingredient.get("name"))
        english_name = localized(ingredient.get("name"), "en")
        quantity = quantity_text(ingredient.get("quantity"), ingredient.get("unit"))
        note = localized(ingredient.get("note"))
        line = f"{ingredient_name} ({english_name}), {quantity}"
        if note:
            line += f"; примечание: {note}"
        ingredients_text.append(line)
    parts.append("Ингредиенты: " + "; ".join(ingredients_text))

    steps_text = [
        localized(step.get("text"))
        for step in (recipe.get("steps") or [])
        if isinstance(step, dict) and localized(step.get("text"))
    ]
    parts.append("Приготовление: " + " ".join(steps_text))

    prep, cook = recipe.get("prepMinutes"), recipe.get("cookMinutes")
    if prep is not None or cook is not None:
        parts.append(
            f"Время: подготовка {prep if prep is not None else 'н/д'} мин., "
            f"приготовление {cook if cook is not None else 'н/д'} мин."
        )

    nutrition = recipe.get("nutritionPerServing") or {}
    if nutrition:
        parts.append(
            "Пищевая ценность на порцию: "
            f"{nutrition.get('calories', 'н/д')} ккал, "
            f"белки {nutrition.get('protein', 'н/д')} г, "
            f"жиры {nutrition.get('fat', 'н/д')} г, "
            f"углеводы {nutrition.get('carbs', 'н/д')} г"
        )

    return "\n".join(part for part in parts if part.strip() and not part.endswith(": "))


def build_metadata(
    recipe: dict[str, Any], countries_by_code: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    country = countries_by_code.get(str(recipe.get("country")), {})
    nutrition = recipe.get("nutritionPerServing") or {}
    prep, cook = recipe.get("prepMinutes"), recipe.get("cookMinutes")
    metadata: dict[str, Any] = {
        "slug": str(recipe.get("slug") or ""),
        "title": localized(recipe.get("name")) or str(recipe.get("slug") or ""),
        "country_code": str(recipe.get("country") or "unknown"),
        "country_name_ru": localized(country.get("name")) or "unknown",
        "cuisine_ru": localized(country.get("cuisine")) or "unknown",
        "category": str(recipe.get("category") or "unknown"),
        "difficulty": str(recipe.get("difficulty") or "unknown"),
        "base_servings": int(recipe.get("baseServings") or 1),
        "diets": ",".join(str(item) for item in (recipe.get("diets") or [])) or "none",
    }
    if isinstance(prep, (int, float)) and isinstance(cook, (int, float)):
        metadata["total_minutes"] = int(prep + cook)
    if isinstance(nutrition.get("calories"), (int, float)):
        metadata["calories"] = float(nutrition["calories"])
    return metadata


def find_source_file(value: str | None) -> Path:
    if value:
        path = Path(value).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Файл рецептов не найден: {path}")
        return path

    candidates = [DATA_DIR / "unitools-recipes-v1.json", Path(__file__).resolve().parent / "unitools-recipes-v1.json"]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "Не найден unitools-recipes-v1.json. Положи его в папку data рядом с проектом "
        "или передай путь через --source."
    )


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def run_indexing(source_path: Path, model_name: str = DEFAULT_MODEL) -> int:
    print(f"[RAG] Читаю набор рецептов: {source_path}", flush=True)
    with source_path.open("r", encoding="utf-8") as file:
        dataset = json.load(file)
    if not isinstance(dataset, dict):
        raise ValueError("Корень JSON должен быть объектом.")

    recipes = dataset.get("recipes")
    countries = dataset.get("countries") or []
    if not isinstance(recipes, list) or not recipes:
        raise ValueError("В JSON не найден непустой массив recipes.")
    if not all(isinstance(item, dict) for item in recipes):
        raise ValueError("Все элементы массива recipes должны быть объектами.")

    countries_by_code = {
        str(country.get("code")): country
        for country in countries
        if isinstance(country, dict) and country.get("code")
    }
    documents = [build_search_document(recipe, countries_by_code) for recipe in recipes]
    ids = [str(recipe.get("slug") or "").strip() for recipe in recipes]
    if any(not recipe_id for recipe_id in ids):
        raise ValueError("У одного или нескольких рецептов отсутствует slug.")
    if len(set(ids)) != len(ids):
        raise ValueError("В исходном JSON обнаружены повторяющиеся slug.")
    metadatas = [build_metadata(recipe, countries_by_code) for recipe in recipes]

    print(f"[RAG] Загружаю embedding-модель: {model_name}", flush=True)
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise RuntimeError(
            "Не установлен sentence-transformers. Выполни: pip install sentence-transformers"
        ) from error

    model = SentenceTransformer(model_name, device="cpu")
    passages = [f"passage: {document}" for document in documents]
    embeddings = model.encode(
        passages,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    if len(embeddings) != len(recipes):
        raise RuntimeError("Количество эмбеддингов не совпадает с количеством рецептов.")

    try:
        import lancedb
    except Exception as error:
        raise RuntimeError(
            "Не удалось импортировать LanceDB. Проверь установку: pip install lancedb. "
            f"Исходная ошибка: {type(error).__name__}: {error}"
        ) from error

    generation_id = uuid.uuid4().hex
    table_name = f"{COLLECTION_NAME}_{generation_id[:12]}"
    LANCE_DB_DIR.mkdir(parents=True, exist_ok=True)
    db = lancedb.connect(str(LANCE_DB_DIR))

    records = []
    for doc, embedding, metadata, recipe_id in zip(documents, embeddings, metadatas, ids, strict=True):
        records.append({"id": recipe_id, "text": doc, "vector": embedding.tolist(), **metadata})

    print(f"[RAG] Создаю временную таблицу {table_name}: {len(records)} рецептов...", flush=True)
    table = db.create_table(table_name, data=records, mode="create")
    if table.count_rows() != len(recipes):
        raise RuntimeError("Контроль количества строк LanceDB не пройден.")

    try:
        table.create_index(metric="cosine", vector_column_name="vector")
        print("[RAG] Векторный индекс создан (cosine).", flush=True)
    except Exception as error:
        # Для небольшого корпуса LanceDB может выполнять точный поиск без IVF-индекса.
        print(f"[RAG] Индекс ANN не создан; будет доступен поиск по таблице: {error}", flush=True)

    database = RecipeDatabase()
    saved_count = database.replace_all(
        recipes,
        countries_by_code,
        generation_id=generation_id,
        embedding_model=model_name,
        table_name=table_name,
    )
    if saved_count != len(records):
        raise RuntimeError("Количество записей SQLite не совпало с количеством записей LanceDB.")

    info = {
        "name": dataset.get("name", "UniTools World Recipes"),
        "version": dataset.get("version"),
        "homepage": dataset.get("homepage") or dataset.get("landingPage"),
        "license": dataset.get("license"),
        "licenseUrl": dataset.get("licenseUrl"),
        "attribution": dataset.get("attribution"),
        "generatedAt": dataset.get("generatedAt"),
        "embeddingModel": model_name,
        "recipeCount": saved_count,
        "vectorStore": "lancedb",
        "tableName": table_name,
        "generationId": generation_id,
    }
    _atomic_write_json(DATA_DIR / "recipe_dataset_info.json", info)

    # Старые таблицы удаляем только после публикации нового состояния.
    try:
        for old_name in db.table_names():
            if old_name.startswith(COLLECTION_NAME + "_") and old_name != table_name:
                db.drop_table(old_name)
    except Exception as error:
        print(f"[RAG] Не удалось удалить старые таблицы (не критично): {error}", flush=True)

    print("\n[RAG] Индексация завершена.", flush=True)
    print(f"[RAG] Рецептов в SQLite: {saved_count}", flush=True)
    print(f"[RAG] Таблица LanceDB: {table_name}", flush=True)
    print(f"[RAG] SQLite: {database.db_path}", flush=True)
    print(f"[RAG] LanceDB: {LANCE_DB_DIR}", flush=True)
    return saved_count


def main() -> int:
    parser = argparse.ArgumentParser(description="Индексация UniTools World Recipes для RAG (LanceDB)")
    parser.add_argument("--source", help="Путь к unitools-recipes-v1.json")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Sentence-Transformers model")
    args = parser.parse_args()
    try:
        source = find_source_file(args.source)
        run_indexing(source, args.model)
        return 0
    except Exception as error:
        print(f"[RAG] Ошибка индексации: {type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
