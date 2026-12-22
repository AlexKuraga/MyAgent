import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "culinary_assistant.db"


def _init_db(connection: sqlite3.Connection) -> None:
    """Создаёт таблицу users, если её ещё нет."""
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id       INTEGER PRIMARY KEY AUTOINCREMENT,
            user     TEXT    NOT NULL,
            allergies TEXT
        )
        """
    )
    connection.commit()


def get_connection() -> sqlite3.Connection:
    # Флаг нужен, чтобы понять: файл существовал до подключения или нет
    db_existed = DB_PATH.exists()

    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row

    # Если файла не было (или таблицы в нём нет) — создаём схему
    if not db_existed:
        _init_db(connection)

    return connection