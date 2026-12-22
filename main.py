from __future__ import annotations

import asyncio
import html
import json
import multiprocessing as mp
import queue
import traceback
from typing import Any

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication,
    QAbstractItemView,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QPlainTextEdit,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
    QHeaderView,
)

from langchain_core.messages import AIMessage, HumanMessage
from database.connection import get_connection


DEFAULT_PROFILE_ID = "default"
EMPTY_ANSWER = "Не удалось получить текстовый ответ даже после повторной попытки."


# ---------------------------------------------------------------------------
# Логика работы агента (выполняется в отдельном процессе)
# ---------------------------------------------------------------------------

def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("text"):
                parts.append(str(block["text"]))
            else:
                block_text = getattr(block, "text", None)
                if block_text:
                    parts.append(str(block_text))
        return "\n".join(part for part in parts if part).strip()

    return str(content).strip() if content is not None else ""


def _last_assistant_text(messages: list[Any]) -> str:
    """Возвращает последнее текстовое AI-сообщение, пропуская пустые tool-call."""
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            if getattr(message, "tool_calls", None) and not _content_to_text(message.content):
                continue
            return _content_to_text(message.content)
    return ""


async def _invoke_with_one_empty_retry(
    agent: Any,
    messages: list[Any],
) -> tuple[list[Any], str]:
    result = await agent.ainvoke({"messages": messages})
    updated_messages = list(result.get("messages", messages))
    answer = _last_assistant_text(updated_messages)

    if answer:
        return updated_messages, answer

    recovery_message = HumanMessage(
        content=(
            "Предыдущий ход завершился без текстового ответа. Сформируй ответ пользователю "
            "на основе уже полученной истории и результатов инструментов. Не вызывай инструменты "
            "повторно. Если необходимых данных нет, прямо сообщи об этом и не выдумывай результат."
        )
    )

    retry_result = await agent.ainvoke(
        {"messages": updated_messages + [recovery_message]}
    )
    updated_messages = list(retry_result.get("messages", updated_messages))
    answer = _last_assistant_text(updated_messages)
    return updated_messages, answer


def _agent_process_main(input_queue: Any, output_queue: Any) -> None:
    """
    Процесс агента. Один event loop используется на протяжении всего диалога,
    что важно для асинхронных MCP-клиентов и других объектов с привязкой к loop.
    """

    async def run() -> None:
        try:
            from agent.factory import create_culinary_agent

            agent = create_culinary_agent()
        except Exception as exc:
            output_queue.put(
                ("fatal", f"Не удалось создать агента: {type(exc).__name__}: {exc}")
            )
            return

        messages: list[Any] = []
        output_queue.put(("ready", None))

        while True:
            command_data = await asyncio.to_thread(input_queue.get)
            if not command_data:
                continue

            command, payload = command_data
            if command == "stop":
                break

            if command != "message":
                continue

            user_message = HumanMessage(content=str(payload))
            try:
                messages, answer = await _invoke_with_one_empty_retry(
                    agent,
                    messages + [user_message],
                )
                output_queue.put(("answer", answer or EMPTY_ANSWER))
            except Exception as exc:
                # Не передаём traceback в интерфейс: достаточно типа и текста ошибки.
                output_queue.put(
                    ("error", f"{type(exc).__name__}: {exc}")
                )

    try:
        asyncio.run(run())
    except BaseException as exc:
        try:
            output_queue.put(
                ("fatal", f"Ошибка процесса агента: {type(exc).__name__}: {exc}")
            )
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Работа с таблицей профилей
# ---------------------------------------------------------------------------

def _parse_allergies(value: Any) -> list[str]:
    if value is None or value == "":
        return []

    if isinstance(value, list):
        return [str(item) for item in value]

    try:
        parsed = json.loads(value)
        if isinstance(parsed, list):
            return [str(item) for item in parsed]
        if parsed is None:
            return []
        return [str(parsed)]
    except (TypeError, json.JSONDecodeError):
        return [str(value)]


def _load_profiles() -> list[tuple[str, list[str]]]:
    """Читает все профили из той же БД, которую использует tools.profile."""
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT user, allergies FROM users ORDER BY user"
        ).fetchall()

        profiles: list[tuple[str, list[str]]] = []
        for row in rows:
            try:
                user_id = str(row["user"])
                raw_allergies = row["allergies"]
            except (TypeError, KeyError, IndexError):
                user_id = str(row[0])
                raw_allergies = row[1]

            profiles.append((user_id, _parse_allergies(raw_allergies)))

        return profiles
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Виджеты интерфейса
# ---------------------------------------------------------------------------

class MessageInput(QPlainTextEdit):
    """Многострочное поле ввода; Ctrl+Enter отправляет сообщение."""

    send_requested = pyqtSignal()

    def keyPressEvent(self, event) -> None:
        if (
            event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
            and event.modifiers() & Qt.KeyboardModifier.ControlModifier
        ):
            self.send_requested.emit()
            event.accept()
            return

        super().keyPressEvent(event)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()

        self.setWindowTitle("Кулинарный советник")
        self.resize(1050, 760)
        self.setMinimumSize(760, 560)

        self.mp_context = mp.get_context("spawn")
        self.agent_process = None
        self.input_queue = None
        self.output_queue = None

        self.agent_ready = False
        self.agent_busy = False
        self.worker_state = "stopped"
        self.is_closing = False

        self._build_ui()
        self._apply_styles()

        self._refresh_profiles()
        self._append_chat(
            "Советник",
            "Здравствуйте! Я кулинарный советник. Напишите, что хотите приготовить "
            "или какие продукты у вас есть.\n\n"
            "Для отправки сообщения нажмите кнопку или используйте Ctrl+Enter.",
            "assistant",
        )

        self.poll_timer = QTimer(self)
        self.poll_timer.setInterval(100)
        self.poll_timer.timeout.connect(self._poll_agent)
        self.poll_timer.start()

        self._start_agent_process()

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)

        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(18, 16, 18, 12)
        root_layout.setSpacing(12)

        header_layout = QHBoxLayout()
        title = QLabel("Кулинарный советник")
        title.setObjectName("appTitle")
        header_layout.addWidget(title)
        header_layout.addStretch()

        self.profile_label = QLabel("Профиль: загрузка...")
        self.profile_label.setObjectName("profileLabel")
        self.profile_label.setWordWrap(True)
        self.profile_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        header_layout.addWidget(self.profile_label, 1)

        self.restart_button = QPushButton("↻  Перезапустить")
        self.restart_button.setToolTip(
            "Завершить текущий процесс агента, очистить чат и начать заново"
        )
        self.restart_button.clicked.connect(self._restart_agent)
        header_layout.addWidget(self.restart_button)

        root_layout.addLayout(header_layout)

        self.tabs = QTabWidget()
        self.tabs.currentChanged.connect(self._on_tab_changed)
        root_layout.addWidget(self.tabs, 1)

        # Вкладка чата.
        chat_page = QWidget()
        chat_layout = QVBoxLayout(chat_page)
        chat_layout.setContentsMargins(8, 12, 8, 8)
        chat_layout.setSpacing(10)

        self.chat_view = QTextBrowser()
        self.chat_view.setReadOnly(True)
        self.chat_view.setOpenExternalLinks(False)
        self.chat_view.setPlaceholderText("История диалога появится здесь.")
        chat_layout.addWidget(self.chat_view, 1)

        input_layout = QHBoxLayout()
        input_layout.setSpacing(10)

        self.message_input = MessageInput()
        self.message_input.setPlaceholderText(
            "Введите сообщение... (Ctrl+Enter — отправить)"
        )
        self.message_input.setFixedHeight(94)
        self.message_input.send_requested.connect(self._send_message)
        input_layout.addWidget(self.message_input, 1)

        self.send_button = QPushButton("Отправить")
        self.send_button.setObjectName("sendButton")
        self.send_button.setMinimumWidth(120)
        self.send_button.setMinimumHeight(48)
        self.send_button.clicked.connect(self._send_message)
        input_layout.addWidget(self.send_button)

        chat_layout.addLayout(input_layout)
        self.tabs.addTab(chat_page, "Чат")

        # Вкладка профилей.
        profiles_page = QWidget()
        profiles_layout = QVBoxLayout(profiles_page)
        profiles_layout.setContentsMargins(8, 12, 8, 8)
        profiles_layout.setSpacing(10)

        profiles_description = QLabel(
            "Список профилей из локальной базы данных. "
            "Таблица предназначена для просмотра."
        )
        profiles_description.setObjectName("mutedLabel")
        profiles_layout.addWidget(profiles_description)

        self.profiles_table = QTableWidget(0, 2)
        self.profiles_table.setHorizontalHeaderLabels(["Пользователь", "Аллергены"])
        self.profiles_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.profiles_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.profiles_table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self.profiles_table.verticalHeader().setVisible(False)
        self.profiles_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.ResizeToContents
        )
        self.profiles_table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.Stretch
        )
        profiles_layout.addWidget(self.profiles_table, 1)

        profiles_footer = QHBoxLayout()
        profiles_footer.addStretch()
        self.refresh_profiles_button = QPushButton("Обновить")
        self.refresh_profiles_button.clicked.connect(self._refresh_profiles)
        profiles_footer.addWidget(self.refresh_profiles_button)
        profiles_layout.addLayout(profiles_footer)

        self.tabs.addTab(profiles_page, "Профили")

        self.statusBar().showMessage("Подготовка агента...")

    def _apply_styles(self) -> None:
        # Спокойная пастельная палитра: шалфейный фон и мягкие мятные акценты.
        self.setStyleSheet(
            """
            QMainWindow {
                background: #edf3eb;
            }
            QWidget {
                color: #344238;
                font-size: 13px;
            }
            QLabel#appTitle {
                font-size: 21px;
                font-weight: 700;
                color: #344b3b;
            }
            QLabel#profileLabel {
                color: #5e7563;
                padding: 7px 11px;
                background: #e3ede1;
                border: 1px solid #d3e1d1;
                border-radius: 8px;
            }
            QLabel#mutedLabel {
                color: #718174;
            }
            QTabWidget::pane {
                border: 1px solid #d5e1d3;
                border-radius: 9px;
                background: #f8fbf6;
                top: -1px;
            }
            QTabBar::tab {
                background: #e2ebe0;
                color: #627465;
                padding: 9px 18px;
                margin-right: 4px;
                border-top-left-radius: 7px;
                border-top-right-radius: 7px;
            }
            QTabBar::tab:selected {
                background: #f8fbf6;
                color: #344b3b;
                font-weight: 600;
            }
            QTextBrowser {
                background: #edf5eb;
                border: 1px solid #d5e3d2;
                border-radius: 8px;
                padding: 9px;
                selection-background-color: #c9dfc8;
            }
            QPlainTextEdit, QTableWidget {
                background: #fbfdf9;
                border: 1px solid #d5e1d3;
                border-radius: 8px;
                padding: 9px;
                selection-background-color: #c9dfc8;
            }
            QPlainTextEdit:focus {
                border: 1px solid #9dbb9c;
            }
            QPushButton {
                background: #e4ede1;
                color: #465e49;
                border: 1px solid #cfddcd;
                border-radius: 7px;
                padding: 9px 14px;
            }
            QPushButton:hover {
                background: #d9e7d6;
            }
            QPushButton:disabled {
                color: #9aa79b;
                background: #edf2eb;
                border-color: #e0e8de;
            }
            QPushButton#sendButton {
                color: #ffffff;
                background: #789b7b;
                border: 1px solid #789b7b;
                font-weight: 600;
            }
            QPushButton#sendButton:hover {
                background: #688b6c;
                border-color: #688b6c;
            }
            QHeaderView::section {
                background: #e9f0e6;
                color: #4d6350;
                border: none;
                border-bottom: 1px solid #d5e1d3;
                padding: 9px;
                font-weight: 600;
            }
            QStatusBar {
                color: #647568;
                background: #edf3eb;
            }
            """
        )

    # ------------------------------------------------------------------
    # Чат
    # ------------------------------------------------------------------

    def _append_chat(self, speaker: str, message: str, kind: str) -> None:
        safe_message = html.escape(str(message)).replace("\n", "<br>")
        if kind == "user":
            color = "#55735a"
            alignment = "right"
            background = "#e0eddd"
        elif kind == "system":
            color = "#718174"
            alignment = "center"
            background = "#e8f0e6"
        else:
            color = "#344238"
            alignment = "left"
            background = "#f8fbf6"

        self.chat_view.append(
            f'<div style="margin: 8px 2px; text-align: {alignment};">'
            f'<span style="display: inline-block; max-width: 88%; '
            f'background: {background}; border-radius: 10px; padding: 9px 12px; '
            f'text-align: left;">'
            f'<b style="color: {color};">{html.escape(speaker)}</b><br>'
            f'{safe_message}'
            f'</span></div>'
        )
        cursor = self.chat_view.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        self.chat_view.setTextCursor(cursor)
        self.chat_view.ensureCursorVisible()

    def _send_message(self) -> None:
        if not self.agent_ready or self.agent_busy or self.input_queue is None:
            return

        user_text = self.message_input.toPlainText().strip()
        if not user_text:
            return

        self._append_chat("Вы", user_text, "user")
        self.message_input.clear()

        try:
            self.input_queue.put(("message", user_text))
        except Exception as exc:
            self._append_chat(
                "Система",
                f"Не удалось отправить сообщение агенту: {exc}",
                "system",
            )
            return

        self.agent_busy = True
        self._update_controls()
        self.statusBar().showMessage("Советник обрабатывает запрос...")

    # ------------------------------------------------------------------
    # Процесс агента
    # ------------------------------------------------------------------

    def _start_agent_process(self) -> None:
        if self.is_closing:
            return

        self.agent_ready = False
        self.agent_busy = False
        self.worker_state = "starting"
        self._update_controls()
        self.statusBar().showMessage("Подключение к агенту и MCP-инструментам...")

        try:
            self.input_queue = self.mp_context.Queue()
            self.output_queue = self.mp_context.Queue()
            self.agent_process = self.mp_context.Process(
                target=_agent_process_main,
                args=(self.input_queue, self.output_queue),
                daemon=True,
                name="CulinaryAgentProcess",
            )
            self.agent_process.start()
        except Exception as exc:
            self.worker_state = "failed"
            self._append_chat(
                "Система",
                f"Не удалось запустить процесс агента: {type(exc).__name__}: {exc}",
                "system",
            )
            self.statusBar().showMessage("Не удалось запустить агента.")
            self._update_controls()

    def _poll_agent(self) -> None:
        if self.output_queue is not None:
            while True:
                try:
                    event, payload = self.output_queue.get_nowait()
                except queue.Empty:
                    break
                except (EOFError, OSError, ValueError):
                    break

                if event == "ready":
                    self.agent_ready = True
                    self.worker_state = "ready"
                    self.statusBar().showMessage("Советник готов к работе.")
                    self._append_chat(
                        "Система",
                        "Советник подключён и готов принимать сообщения.",
                        "system",
                    )
                    self._update_controls()

                elif event == "answer":
                    self._append_chat("Советник", str(payload), "assistant")
                    self.agent_busy = False
                    self.worker_state = "ready"
                    self.statusBar().showMessage("Готово.")
                    self._update_controls()

                elif event == "error":
                    self._append_chat(
                        "Ошибка агента",
                        str(payload),
                        "system",
                    )
                    self.agent_busy = False
                    self.worker_state = "ready"
                    self.statusBar().showMessage(
                        "При обработке запроса произошла ошибка. Можно попробовать ещё раз "
                        "или перезапустить диалог."
                    )
                    self._update_controls()

                elif event == "fatal":
                    self.agent_ready = False
                    self.agent_busy = False
                    self.worker_state = "failed"
                    self._append_chat("Ошибка запуска агента", str(payload), "system")
                    self.statusBar().showMessage(
                        "Агент не запущен. Нажмите «Перезапустить»."
                    )
                    self._update_controls()

        if (
            self.agent_process is not None
            and self.worker_state not in ("failed", "stopped")
            and not self.agent_process.is_alive()
        ):
            self.agent_ready = False
            self.agent_busy = False
            self.worker_state = "failed"
            self._append_chat(
                "Система",
                "Процесс агента неожиданно завершился. "
                "Нажмите «Перезапустить», чтобы создать новый диалог.",
                "system",
            )
            self.statusBar().showMessage("Процесс агента завершён.")
            self._update_controls()

    def _update_controls(self) -> None:
        can_send = self.agent_ready and not self.agent_busy and not self.is_closing
        self.message_input.setEnabled(can_send)
        self.send_button.setEnabled(can_send)

        if self.agent_busy:
            self.send_button.setText("Ожидание...")
        else:
            self.send_button.setText("Отправить")

        self.restart_button.setEnabled(not self.is_closing)

    def _stop_agent_process(self, force: bool) -> None:
        process = self.agent_process
        input_queue = self.input_queue
        output_queue = self.output_queue

        if process is not None:
            try:
                if process.is_alive():
                    if not force and input_queue is not None:
                        try:
                            input_queue.put(("stop", None))
                        except Exception:
                            pass

                    process.join(timeout=0.8 if not force else 0.1)

                    if process.is_alive():
                        process.terminate()
                        process.join(timeout=0.8)

                    if process.is_alive() and hasattr(process, "kill"):
                        process.kill()
                        process.join(timeout=0.8)

                if not process.is_alive():
                    process.close()
            except (OSError, ValueError):
                pass

        for q in (input_queue, output_queue):
            if q is not None:
                try:
                    q.cancel_join_thread()
                    q.close()
                except (OSError, ValueError):
                    pass

        self.agent_process = None
        self.input_queue = None
        self.output_queue = None
        self.agent_ready = False
        self.agent_busy = False

    def _restart_agent(self) -> None:
        if self.is_closing:
            return

        self._stop_agent_process(force=True)
        self.chat_view.clear()
        self.message_input.clear()
        self.worker_state = "stopped"

        self._append_chat(
            "Система",
            "Диалог сброшен. Запускаю нового экземпляра советника...",
            "system",
        )
        self._start_agent_process()

    # ------------------------------------------------------------------
    # Профили
    # ------------------------------------------------------------------

    def _refresh_profiles(self) -> None:
        self.profiles_table.setRowCount(0)

        try:
            profiles = _load_profiles()
        except Exception as exc:
            self.profile_label.setText(
                f"Профиль: {DEFAULT_PROFILE_ID} · ошибка чтения БД"
            )
            self.profiles_table.setRowCount(1)
            self.profiles_table.setItem(
                0,
                0,
                QTableWidgetItem("Ошибка загрузки"),
            )
            self.profiles_table.setItem(
                0,
                1,
                QTableWidgetItem(str(exc)),
            )
            return

        default_allergies: list[str] | None = None

        for user_id, allergies in profiles:
            row_index = self.profiles_table.rowCount()
            self.profiles_table.insertRow(row_index)

            user_item = QTableWidgetItem(user_id)
            if user_id == DEFAULT_PROFILE_ID:
                user_item.setText(f"{user_id}  (текущий)")
                default_allergies = allergies

            allergies_text = ", ".join(allergies) if allergies else "Не указаны"

            self.profiles_table.setItem(row_index, 0, user_item)
            self.profiles_table.setItem(
                row_index,
                1,
                QTableWidgetItem(allergies_text),
            )

        if default_allergies is None:
            self.profile_label.setText(
                f"Профиль: {DEFAULT_PROFILE_ID} · запись не найдена в БД"
            )
        else:
            allergies_text = (
                ", ".join(default_allergies) if default_allergies else "не указаны"
            )
            self.profile_label.setText(
                f"Профиль: {DEFAULT_PROFILE_ID} · аллергены: {allergies_text}"
            )

        if not profiles:
            self.profiles_table.setRowCount(1)
            self.profiles_table.setItem(
                0, 0, QTableWidgetItem("Профили не найдены")
            )
            self.profiles_table.setItem(0, 1, QTableWidgetItem(""))

    def _on_tab_changed(self, index: int) -> None:
        if index == 1:
            self._refresh_profiles()

    # ------------------------------------------------------------------
    # Завершение приложения
    # ------------------------------------------------------------------

    def closeEvent(self, event) -> None:
        self.is_closing = True
        self.poll_timer.stop()
        self._update_controls()
        self._stop_agent_process(force=False)
        event.accept()


def main() -> None:
    mp.freeze_support()
    app = QApplication([])
    app.setApplicationName("Кулинарный советник")

    window = MainWindow()
    window.show()

    app.exec()


if __name__ == "__main__":
    main()
