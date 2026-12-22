import json
from langchain_core.tools import tool
from database.connection import get_connection


@tool
def get_user_allergies(user_id: str) -> dict:
    """
    Получить список аллергенов пользователя из базы данных.
    
    user_id: идентификатор пользователя (например, "default" или имя).
    """
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT allergies FROM users WHERE user = ?",
            (user_id,)
        ).fetchone()
        
        if row is None:
            return {"found": False, "allergies": []}
        
        allergies = json.loads(row["allergies"]) if row["allergies"] else []
        return {"found": True, "allergies": allergies}
    finally:
        conn.close()


@tool
def save_user_allergies(user_id: str, allergies: list[str]) -> dict:
    """
    Сохранить или обновить список аллергенов пользователя.
    
    user_id: идентификатор пользователя.
    allergies: список аллергенов, например ["арахис", "молоко"].
    """
    conn = get_connection()
    try:
        existing = conn.execute(
            "SELECT id FROM users WHERE user = ?",
            (user_id,)
        ).fetchone()
        
        allergies_json = json.dumps(allergies, ensure_ascii=False)
        
        if existing:
            conn.execute(
                "UPDATE users SET allergies = ? WHERE user = ?",
                (allergies_json, user_id)
            )
        else:
            conn.execute(
                "INSERT INTO users (user, allergies) VALUES (?, ?)",
                (user_id, allergies_json)
            )
        
        conn.commit()
        return {"saved": True, "user_id": user_id, "allergies": allergies}
    finally:
        conn.close()