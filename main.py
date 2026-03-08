# main.py
import sys
from PyQt5.QtWidgets import QApplication, QStackedWidget

from pages.page1_answer import Page1Answer
from pages.page2_rectify import Page2Rectify
from pages.page3_result import Page3Result


class MainWindow(QStackedWidget):
    def __init__(self):
        super().__init__()

        self.page1 = Page1Answer(on_done=lambda: self.setCurrentIndex(1))
        self.page2 = Page2Rectify(on_done=self.to_page3)
        self.page3 = Page3Result()

        self.addWidget(self.page1)
        self.addWidget(self.page2)
        self.addWidget(self.page3)

    def to_page3(self):
        self.page3.refresh()
        self.setCurrentIndex(2)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = MainWindow()
    win.resize(900, 600)
    win.show()
    sys.exit(app.exec_())
