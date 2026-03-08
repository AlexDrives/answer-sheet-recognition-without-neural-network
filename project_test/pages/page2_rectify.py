# pages/page2_rectify.py
import cv2
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QMessageBox
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap

from preprocess import preprocess_answer_sheet, load_config, enhance_for_recognition

from geometry import (
    warp_to_template,
    warp_by_Q_inv,
    transform_points,
    crop_by_rect,
    order_corners,
    quad_from_contour
)
from identify_score import grade_single_choice
from state import APP_STATE


# =========================
# 工具：OpenCV → QPixmap
# =========================
def cvimg_to_qpixmap(img_bgr):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = img_rgb.shape
    bytes_per_line = ch * w
    qimg = QImage(
        img_rgb.data, w, h,
        bytes_per_line,
        QImage.Format_RGB888
    )
    return QPixmap.fromImage(qimg)


class Page2Rectify(QWidget):
    def __init__(self, on_done=None):
        super().__init__()
        self.on_done = on_done

        # ---------- config ----------
        self.pre_cfg = load_config("configs/preprocess.yaml")
        self.geo_cfg = load_config("configs/geometry.yaml")

        self._load_template()

        self.current_img = None
        self.rectified = None

        # ---------- UI ----------
        self._init_ui()

    # =========================
    # UI
    # =========================
    def _init_ui(self):
        main_layout = QVBoxLayout()

        img_layout = QHBoxLayout()

        self.label_input_img = QLabel("原始拍摄图")
        self.label_rectified_img = QLabel("校正后图")

        for lb in (self.label_input_img, self.label_rectified_img):
            lb.setAlignment(Qt.AlignCenter)
            lb.setStyleSheet("border:1px solid #999;")
            lb.setMinimumSize(400, 500)

        img_layout.addWidget(self.label_input_img)
        img_layout.addWidget(self.label_rectified_img)

        btn_layout = QHBoxLayout()
        btn_load = QPushButton("上传答题卡")
        btn_run = QPushButton("执行几何校正")

        btn_load.clicked.connect(self.load_image)
        btn_run.clicked.connect(self.run_rectify)

        btn_layout.addWidget(btn_load)
        btn_layout.addWidget(btn_run)

        main_layout.addLayout(img_layout)
        main_layout.addLayout(btn_layout)
        self.setLayout(main_layout)

    # =========================
    # 模板加载
    # =========================
    def _load_template(self):
        res = preprocess_answer_sheet("data/original.jpg", self.pre_cfg)
        A = order_corners(quad_from_contour(res["sheet_contour"]))
        self.geo_cfg["A_original"] = A
        self.original_img = res["original"]

    # =========================
    # 上传图片
    # =========================
    def load_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择答题卡图片", "", "Images (*.jpg *.png)"
        )
        if not path:
            return

        self.current_img = cv2.imread(path)
        if self.current_img is None:
            QMessageBox.warning(self, "错误", "图片读取失败")
            return

        pix = cvimg_to_qpixmap(self.current_img)
        self.label_input_img.setPixmap(
            pix.scaled(
                self.label_input_img.size(),
                Qt.KeepAspectRatio
            )
        )
        self.label_rectified_img.clear()

    # =========================
    # 执行几何校正
    # =========================
    def run_rectify(self):
        if self.current_img is None:
            QMessageBox.warning(self, "错误", "请先上传图片")
            return

        # --- preprocess（内存版） ---
        gray = cv2.cvtColor(self.current_img, cv2.COLOR_BGR2GRAY)
        th = self.pre_cfg["threshold"]
        binary = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            th["block_size"], th["C"]
        )
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            QMessageBox.warning(self, "失败", "未检测到答题卡")
            return

        sheet_contour = max(contours, key=cv2.contourArea)

        # --- 几何校正 ---
        try:
            _, A_p, B_p, Q_inv = warp_to_template(
                self.current_img,
                sheet_contour,
                self.geo_cfg,
                self.original_img
            )
            warped = warp_by_Q_inv(self.current_img, Q_inv)
            B_rect = transform_points(B_p, Q_inv)
            rectified, _ = crop_by_rect(warped, B_rect)
        except Exception as e:
            QMessageBox.critical(self, "校正失败", str(e))
            return
        #rectified = enhance_for_recognition(rectified)
        self.rectified = rectified
        

        # --- 显示校正后图 ---
        pix = cvimg_to_qpixmap(rectified)
        self.label_rectified_img.setPixmap(
            pix.scaled(
                self.label_rectified_img.size(),
                Qt.KeepAspectRatio
            )
        )

        # --- 确认批改 ---
        reply = QMessageBox.question(
            self, "确认", "几何校正完成，开始批改？",
            QMessageBox.Yes | QMessageBox.No
        )
        if reply != QMessageBox.Yes:
            return

        APP_STATE["rectified_img"] = self.rectified
        APP_STATE["results"] = grade_single_choice(
            self.rectified,
            APP_STATE["answer_key"]
        )

        if self.on_done:
            self.on_done()
