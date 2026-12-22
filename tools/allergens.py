from langchain_core.tools import tool

ALLERGENS = {
    "арахис": ["арахис", "арахисовое масло"],
    "молоко": ["молоко", "сливки", "сыр"],
    "яйца": ["яйцо", "яйца"],
    "глютен": ["пшеница", "пшеничная мука"],
}


@tool
def check_allergens(
    ingredients: list[str],
    user_allergies: list[str]
) -> dict:
    """
    Проверить ингредиенты на наличие известных аллергенов.

    ingredients: список ингредиентов рецепта.
    user_allergies: список аллергенов пользователя.
    """

    conflicts = []

    for ingredient in ingredients:
        normalized = ingredient.lower()

        for allergen, aliases in ALLERGENS.items():

            if allergen not in user_allergies:
                continue

            if any(alias in normalized for alias in aliases):
                conflicts.append({
                    "ingredient": ingredient,
                    "allergen": allergen
                })

    return {
        "safe": len(conflicts) == 0,
        "conflicts": conflicts
    }