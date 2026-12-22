"""Инструмент семантического поиска рецептов через LanceDB и SQLite, без интернет-поиска."""

from __future__ import annotations

from langchain_core.tools import tool

from recipe_retriever import RecipeIndexNotReady, find_recipes


@tool("search_recipes")
def search_recipes(query: str, top_k: int = 3) -> str:
    """Найди подходящие рецепты в локальной базе UniTools через семантический поиск.

    Поиск выполняется по векторам в LanceDB; полные исходные записи извлекаются
    из SQLite по идентификаторам найденных рецептов.

    Используй для запросов о рецептах, блюдах, кухнях, ингредиентах и пищевых
    предпочтениях. По умолчанию возвращает до трёх кандидатов; обычно выбери
    один наиболее подходящий рецепт для пользователя. Это локальная база, а не
    поиск в интернете: инструмент не находит новые страницы и не подтверждает
    актуальность внешних источников.

    Args:
        query: Что пользователь хочет приготовить и какие у него пожелания.
        top_k: Максимум рецептов-кандидатов от 1 до 5.
    """
    try:
        return find_recipes(query=query, top_k=top_k)
    except RecipeIndexNotReady as error:
        return f"Локальный поиск рецептов пока недоступен. {error}"
    except Exception as error:
        return (
            "Ошибка локального поиска рецептов. Не имитируй результаты и не выдумывай рецепт. "
            f"Техническая информация: {type(error).__name__}: {error}"
        )

# Совместимость со старыми импортами; актуальное имя инструмента для агента — search_recipes.
internet_search = search_recipes
