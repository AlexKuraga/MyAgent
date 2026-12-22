"""SQLite-хранилище исходных записей рецептов UniTools и состояние RAG-индекса."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("RECIPE_DATA_DIR", str(PROJECT_DIR / "data"))).resolve()
SQLITE_DB_PATH = Path(os.getenv("RECIPE_SQLITE_PATH", str(DATA_DIR / "recipes.sqlite3"))).resolve()
LANCE_DB_DIR = Path(os.getenv("RECIPE_LANCE_PATH", str(DATA_DIR / "lancedb"))).resolve()


class RecipeDatabase:
    """SQLite-слой. Полный исходный рецепт хранится в payload_json."""

    def __init__(self, db_path: Path | str = SQLITE_DB_PATH) -> None:
        self.db_path = Path(db_path).resolve()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Открывает соединение, фиксирует транзакцию и гарантированно закрывает его."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.db_path, timeout=30)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS recipes (
                    slug TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    country_code TEXT,
                    country_name_ru TEXT,
                    cuisine_ru TEXT,
                    category TEXT,
                    difficulty TEXT,
                    total_minutes INTEGER,
                    calories REAL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_recipes_category ON recipes(category)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_recipes_total_minutes ON recipes(total_minutes)"
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS rag_index_state (
                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                    generation_id TEXT NOT NULL,
                    recipe_count INTEGER NOT NULL,
                    embedding_model TEXT NOT NULL,
                    table_name TEXT NOT NULL
                )
                """
            )

    @staticmethod
    def _localized(value: Any, language: str = "ru") -> str:
        if isinstance(value, dict):
            selected = value.get(language) or value.get("en") or value.get("ru")
            return str(selected).strip() if selected is not None else ""
        return str(value).strip() if value is not None else ""

    @staticmethod
    def _localized_country(value: Any) -> str | None:
        if isinstance(value, dict):
            result = value.get("ru") or value.get("en")
            return str(result) if result is not None else None
        return str(value) if value is not None else None

    def replace_all(
        self,
        recipes: Iterable[dict[str, Any]],
        countries_by_code: dict[str, dict[str, Any]],
        *,
        generation_id: str,
        embedding_model: str,
        table_name: str,
    ) -> int:
        """Атомарно заменяет рецепты и записывает поколение соответствующего RAG-индекса."""
        self.initialize()
        rows: list[tuple[Any, ...]] = []
        seen_slugs: set[str] = set()

        for recipe in recipes:
            if not isinstance(recipe, dict):
                raise ValueError("Каждая запись recipes должна быть JSON-объектом.")
            slug = str(recipe.get("slug") or "").strip()
            if not slug:
                raise ValueError("У одного из рецептов отсутствует slug; индексация остановлена.")
            if slug in seen_slugs:
                raise ValueError(f"Обнаружен повторяющийся slug рецепта: {slug}")
            seen_slugs.add(slug)

            names = recipe.get("name") or {}
            title = self._localized(names) or slug
            country_code = recipe.get("country")
            country = countries_by_code.get(str(country_code), {})
            country_name = self._localized_country(country.get("name"))
            cuisine = self._localized_country(country.get("cuisine"))
            nutrition = recipe.get("nutritionPerServing") or {}
            prep = recipe.get("prepMinutes")
            cook = recipe.get("cookMinutes")
            total_minutes = None
            if isinstance(prep, (int, float)) and isinstance(cook, (int, float)):
                total_minutes = int(prep + cook)

            rows.append(
                (
                    slug,
                    title,
                    country_code,
                    country_name,
                    cuisine,
                    recipe.get("category"),
                    recipe.get("difficulty"),
                    total_minutes,
                    nutrition.get("calories"),
                    json.dumps(recipe, ensure_ascii=False, separators=(",", ":")),
                )
            )

        with self._connect() as connection:
            connection.execute("DELETE FROM recipes")
            connection.executemany(
                """
                INSERT INTO recipes (
                    slug, title, country_code, country_name_ru, cuisine_ru,
                    category, difficulty, total_minutes, calories, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            connection.execute(
                """
                INSERT INTO rag_index_state (
                    singleton, generation_id, recipe_count, embedding_model, table_name
                ) VALUES (1, ?, ?, ?, ?)
                ON CONFLICT(singleton) DO UPDATE SET
                    generation_id = excluded.generation_id,
                    recipe_count = excluded.recipe_count,
                    embedding_model = excluded.embedding_model,
                    table_name = excluded.table_name
                """,
                (generation_id, len(rows), embedding_model, table_name),
            )
        return len(rows)

    def get_many(self, slugs: list[str]) -> list[dict[str, Any]]:
        if not slugs:
            return []

        unique_slugs = list(dict.fromkeys(str(slug) for slug in slugs if slug))
        by_slug: dict[str, dict[str, Any]] = {}
        # Ограничиваем размер IN, чтобы не упираться в лимит параметров SQLite.
        chunk_size = 900
        with self._connect() as connection:
            for start in range(0, len(unique_slugs), chunk_size):
                chunk = unique_slugs[start : start + chunk_size]
                placeholders = ",".join("?" for _ in chunk)
                rows = connection.execute(
                    f"SELECT * FROM recipes WHERE slug IN ({placeholders})", chunk
                ).fetchall()
                for row in rows:
                    item = dict(row)
                    payload = json.loads(item.pop("payload_json"))
                    payload["_db_meta"] = item
                    by_slug[item["slug"]] = payload

        return [by_slug[slug] for slug in unique_slugs if slug in by_slug]

    def get_index_state(self) -> dict[str, Any] | None:
        if not self.db_path.is_file():
            return None
        self.initialize()
        with self._connect() as connection:
            row = connection.execute(
                "SELECT generation_id, recipe_count, embedding_model, table_name "
                "FROM rag_index_state WHERE singleton = 1"
            ).fetchone()
        return dict(row) if row else None

    def count(self) -> int:
        if not self.db_path.exists():
            return 0
        self.initialize()
        with self._connect() as connection:
            row = connection.execute("SELECT COUNT(*) AS count FROM recipes").fetchone()
        return int(row["count"] if row else 0)
