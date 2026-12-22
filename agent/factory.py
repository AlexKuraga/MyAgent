from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend

from agent.config import get_model
from agent.prompts import SYSTEM_PROMPT

from tools.ingredients import get_available_ingredients, save_available_ingredients
from tools.allergens import check_allergens
from tools.profile import get_user_allergies, save_user_allergies
from tools.search import search_recipes
from tools.vkusvill import (
    vkusvill_cart_link_create,
    vkusvill_product_analogs,
    vkusvill_product_details,
    vkusvill_products_search,
    calculate_vkusvill_purchase,
)


def create_culinary_agent():
    """Создаёт агента и регистрирует локальные и MCP-инструменты."""
    model = get_model()

    tools = [
        # Профиль и домашние запасы пользователя.
        get_user_allergies,
        save_user_allergies,
        get_available_ingredients,
        save_available_ingredients,

        # Локальная проверка аллергенов и поиск рецептов в LanceDB.
        check_allergens,
        search_recipes,

        # Разрешённые инструменты официального MCP ВкусВилла.
        vkusvill_products_search,
        vkusvill_product_details,
        vkusvill_product_analogs,
        vkusvill_cart_link_create,
        calculate_vkusvill_purchase,
    ]

    backend = FilesystemBackend(root_dir=".", virtual_mode=True)
    return create_deep_agent(
        model=model,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        skills=["./agent/skills/"],
        backend=backend,
    )
