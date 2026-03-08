# pages/page3_result.py
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QTableWidget,
    QTableWidgetItem, QLabel, QMessageBox
)
from state import APP_STATE


class Page3Result(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout()

        # ===== 总分显示 =====
        self.label_score = QLabel("总分：0 / 0    正确率：0%")
        layout.addWidget(self.label_score)

        # ===== 结果表格 =====
        self.table = QTableWidget()
        layout.addWidget(self.table)
        self.setLayout(layout)

        # 点击题目显示概率分布
        self.table.cellClicked.connect(self.on_cell_clicked)

    def refresh(self):
        self.results = APP_STATE["results"]

        total = len(self.results)
        score = sum(1 for r in self.results if r["correct"])
        acc = (score / total * 100) if total > 0 else 0.0

        # 更新总分显示
        self.label_score.setText(
            f"总分：{score} / {total}    正确率：{acc:.1f}%"
        )

        # 更新表格
        self.table.setRowCount(total)
        self.table.setColumnCount(4)
        self.table.setHorizontalHeaderLabels(
            ["题号", "识别答案", "正确答案", "结果"]
        )

        for i, r in enumerate(self.results):
            self.table.setItem(i, 0, QTableWidgetItem(f"Q{r['qid']+1}"))
            self.table.setItem(i, 1, QTableWidgetItem(r["pred"]))
            self.table.setItem(i, 2, QTableWidgetItem(r["gt"]))
            self.table.setItem(
                i, 3,
                QTableWidgetItem("✔" if r["correct"] else "✘")
            )

    # ===== 点击某题 → 显示概率分布 =====
    def on_cell_clicked(self, row, col):
        if row >= len(self.results):
            return

        r = self.results[row]
        ratios = r["ratios"]

        text = (
            f"Q{r['qid']+1} 选项得分分布\n\n"
            f"A: {ratios[0]:.3f}\n"
            f"B: {ratios[1]:.3f}\n"
            f"C: {ratios[2]:.3f}\n"
            f"D: {ratios[3]:.3f}\n\n"
            f"识别答案: {r['pred']}\n"
            f"正确答案: {r['gt']}"
        )

        QMessageBox.information(self, "选项得分分布", text)
