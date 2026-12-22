import sys
from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QTextEdit, QPushButton
)


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PyQt6 — 2 TextBox + кнопки")
        self.resize(600, 500)

        layout = QVBoxLayout()

        # --- Верхний TextBox ---
        self.top_text = QTextEdit()
        self.top_text.setPlaceholderText("Верхний текстовый блок...")
        layout.addWidget(self.top_text)

        # --- Кнопки под верхним TextBox ---
        top_buttons = QHBoxLayout()
        self.top_btn1 = QPushButton("Кнопка 1 (верх)")
        self.top_btn2 = QPushButton("Кнопка 2 (верх)")
        top_buttons.addWidget(self.top_btn1)
        top_buttons.addWidget(self.top_btn2)
        layout.addLayout(top_buttons)

        # --- Нижний TextBox ---
        self.bottom_text = QTextEdit()
        self.bottom_text.setPlaceholderText("Нижний текстовый блок...")
        layout.addWidget(self.bottom_text)

        # --- Кнопки под нижним TextBox ---
        bottom_buttons = QHBoxLayout()
        self.bottom_btn1 = QPushButton("Кнопка 1 (низ)")
        self.bottom_btn2 = QPushButton("Кнопка 2 (низ)")
        bottom_buttons.addWidget(self.bottom_btn1)
        bottom_buttons.addWidget(self.bottom_btn2)
        layout.addLayout(bottom_buttons)

        self.setLayout(layout)

        # Пример обработчиков (можно убрать)
        self.top_btn1.clicked.connect(lambda: self.top_text.append("Нажата верхняя кнопка 1"))
        self.top_btn2.clicked.connect(lambda: self.top_text.append("Нажата верхняя кнопка 2"))
        self.bottom_btn1.clicked.connect(lambda: self.bottom_text.append("Нажата нижняя кнопка 1"))
        self.bottom_btn2.clicked.connect(lambda: self.bottom_text.append("Нажата нижняя кнопка 2"))


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())