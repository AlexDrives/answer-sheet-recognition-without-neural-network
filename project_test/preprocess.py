import cv2
import yaml
import numpy as np


# preprocess.py
from pathlib import Path
import yaml

def load_config(config_path):
    """
    从项目根目录读取 YAML 配置
    """

    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)



def preprocess_answer_sheet(img_path, config):
    """
    图像预处理：
    1. 彩色图像转灰度
    2. 灰度图像二值化
    3. 基于二值图识别答题卡区域
    """
    
    # 1. 读取彩色图像
    original = cv2.imread(img_path)
    if original is None:
        raise ValueError(f"无法读取图像: {img_path}")

    # 2. 转灰度
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)

    # 3. 二值化（自适应阈值，适合光照不均）
    th_cfg = config["threshold"]
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        th_cfg["block_size"],
        th_cfg["C"]
    )

    # 4. 识别答题卡区域（最大连通区域）
    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    sheet_mask = np.zeros_like(binary)
    sheet_contour = None

    if contours:
        # 找到面积最大的轮廓，视为答题卡区域
        sheet_contour = max(contours, key=cv2.contourArea)
        cv2.drawContours(sheet_mask, [sheet_contour], -1, 255, thickness=-1)

    return {
        "original": original,
        "gray": gray,
        "binary": binary,
        "sheet_mask": sheet_mask,
        "sheet_contour": sheet_contour
    }


def enhance_for_recognition(img_bgr):
    """
    几何校正后，用于识别的增强（正确 Gamma 方向版）：
    1. 降噪
    2. Gamma 亮度补偿（提亮暗图）
    3. CLAHE 拉局部对比
    4. 极轻度锐化
    """
    import cv2
    import numpy as np

    # ===== 0. 亮度评估 =====
    gray0 = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mean_luma = gray0.mean()

    # ===== 1. 非局部均值降噪 =====
    denoised = cv2.fastNlMeansDenoisingColored(
        img_bgr, None,
        h=10, hColor=10,
        templateWindowSize=7,
        searchWindowSize=21
    )

    # ===== 2. 正确方向的 Gamma 补光 =====
    if mean_luma < 120:
        gamma = 1.8   # 很暗
    elif mean_luma < 150:
        gamma = 1.4   # 偏暗
    elif mean_luma < 180:
        gamma = 1.15  # 稍暗
    else:
        gamma = 1.0   # 正常

    table = np.array([
        np.clip((i / 255.0) ** (1.0 / gamma) * 255, 0, 255)
        for i in range(256)
    ]).astype("uint8")

    bright = cv2.LUT(denoised, table)

    # ===== 3. CLAHE（拉局部对比）=====
    lab = cv2.cvtColor(bright, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.5,
        tileGridSize=(8, 8)
    )
    L2 = clahe.apply(L)

    lab2 = cv2.merge([L2, A, B])
    enhanced = cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)

    # ===== 4. 极轻锐化（不放大噪声）=====
    blur = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=0.6)
    sharp = cv2.addWeighted(
        enhanced, 1.12,
        blur, -0.12,
        0
    )

    return sharp
