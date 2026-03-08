# pages/page1_answer.py
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QRadioButton,
    QButtonGroup, QMessageBox, QSpinBox, QScrollArea
)
from PyQt5.QtCore import Qt
from state import APP_STATE


class Page1Answer(QWidget):
    def __init__(self, on_done=None):
        super().__init__()
        self.on_done = on_done
        self.groups = []

        self._init_ui()

    # =========================
    # UI 初始化
    # =========================
    def _init_ui(self):
        main_layout = QVBoxLayout()

        # ---------- 顶部：题目数量 ----------
        top_layout = QHBoxLayout()
        top_layout.addWidget(QLabel("题目数量："))

        self.spin_num = QSpinBox()
        self.spin_num.setRange(1, 200)
        self.spin_num.setValue(10)

        btn_generate = QPushButton("生成题目")
        btn_generate.clicked.connect(self.generate_questions)

        top_layout.addWidget(self.spin_num)
        top_layout.addWidget(btn_generate)
        top_layout.addStretch()

        main_layout.addLayout(top_layout)

        # ---------- 中部：可滚动题目区 ----------
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)

        self.question_container = QWidget()
        self.question_layout = QVBoxLayout()
        self.question_container.setLayout(self.question_layout)

        self.scroll.setWidget(self.question_container)
        main_layout.addWidget(self.scroll)

        # ---------- 底部：确认 ----------
        btn_confirm = QPushButton("确认答案")
        btn_confirm.clicked.connect(self.confirm_answers)
        main_layout.addWidget(btn_confirm)

        self.setLayout(main_layout)

        # 启动时默认生成一次
        self.generate_questions()

    # =========================
    # 生成题目
    # =========================
    def generate_questions(self):
        # 清空旧题目
        while self.question_layout.count():
            item = self.question_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        self.groups.clear()

        n = self.spin_num.value()

        for i in range(n):
            row = QHBoxLayout()
            row.addWidget(QLabel(f"Q{i+1}:"))

            group = QButtonGroup(self)
            for opt in "ABCD":
                btn = QRadioButton(opt)
                group.addButton(btn)
                row.addWidget(btn)

            self.groups.append(group)

            wrapper = QWidget()
            wrapper.setLayout(row)
            self.question_layout.addWidget(wrapper)

        self.question_layout.addStretch()

    # =========================
    # 确认答案
    # =========================
    def confirm_answers(self):
        answers = []

        for i, group in enumerate(self.groups):
            checked = group.checkedButton()
            if checked is None:
                QMessageBox.warning(
                    self,
                    "未完成",
                    f"第 {i+1} 题尚未选择答案"
                )
                return
            answers.append(checked.text())

        # 写入全局状态
        APP_STATE["answer_key"] = answers

        if self.on_done:
            self.on_done()
