
# identify_score.py
# 干净版：仅供 GUI 调用，不包含任何脚本执行、imshow、print

import cv2
import numpy as np
from collections import defaultdict


def option_fill_score1(opt_img):
    """
    返回一个连续值：
    - 数值越小 → 越黑 → 越可能被填涂
    - 不做二值化
    """
    import cv2
    import numpy as np

    gray = cv2.cvtColor(opt_img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    cy, cx = h // 2, w // 2
    r = int(0.35 * min(h, w))

    Y, X = np.ogrid[:h, :w]
    mask = (Y - cy)**2 + (X - cx)**2 <= r*r

    if mask.sum() < 10:
        return 255.0

    return gray[mask].mean()


def option_fill_score2(opt_img):
    """
    使用圆内“低灰度分位数”作为填涂强度
    值越小，越可能被填涂
    """
    import cv2
    import numpy as np

    gray = cv2.cvtColor(opt_img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    cy, cx = h // 2, w // 2
    r = int(0.35 * min(h, w))

    Y, X = np.ogrid[:h, :w]
    mask = (Y - cy)**2 + (X - cx)**2 <= r*r
    pixels = gray[mask]

    if pixels.size < 20:
        return 255.0

    # ⭐ 关键：用低分位而不是均值
    return float(np.percentile(pixels, 20))


def option_fill_texture(opt_img):
    """
    铅笔纹理强度，越大越像被涂
    """
    import cv2
    import numpy as np

    gray = cv2.cvtColor(opt_img, cv2.COLOR_BGR2GRAY)

    # 去除大尺度亮度，仅保留细碎结构
    blur = cv2.GaussianBlur(gray, (9, 9), 0)
    residual = cv2.absdiff(gray, blur)

    return float(np.mean(residual))


def option_fill_structure(opt_img):
    """
    结构破坏评分：
    - 返回值越小 → 结构越被破坏 → 越像被填涂
    - 不依赖亮度、不依赖纹理、不怕黄光
    """

    import cv2
    import numpy as np

    # 1. 灰度
    gray = cv2.cvtColor(opt_img, cv2.COLOR_BGR2GRAY)

    # 2. 自适应二值化（对光照鲁棒）
    bin_img = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        21, 5
    )

    # 3. 行投影（每一行有多少黑像素）
    row_sum = np.sum(bin_img > 0, axis=1)

    # 4. 结构强度：行投影的“起伏程度”
    structure_score = float(np.std(row_sum))

    return structure_score



def option_fill_ratio(opt_img: np.ndarray) -> float:
    """
    输入：单个选项图块（BGR 或灰度），可能包含印刷字母/括号/横线/气泡
    输出：填涂得分（0~1），越大越像“被涂黑”
    关键改进：
      1) 仅保留“低饱和+偏暗”像素（更像铅笔/墨迹），抑制紫红印刷
      2) 仅在ROI的下半部分统计（气泡通常在下部，你的debug图也印证了）
      3) 用“前景面积比例”作为得分（也可改最大连通域）
    """
    if opt_img is None or opt_img.size == 0:
        return 0.0

    # --- 0) 只取更可能出现气泡的区域：下半部 + 去一点边缘 ---
    h0, w0 = opt_img.shape[:2]
    y_start = int(0.45 * h0)   # 丢掉上部的题号/字母/横线（按你图：气泡主要在下半）
    x_l = int(0.08 * w0)
    x_r = int(0.92 * w0)
    roi = opt_img[y_start:, x_l:x_r].copy()
    if roi.size == 0:
        roi = opt_img.copy()

    # --- 1) 颜色抑制印刷：保留“低饱和+偏暗”更像铅笔的像素 ---
    if roi.ndim == 3:
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        H = hsv[:, :, 0].astype(np.uint8)
        S = hsv[:, :, 1].astype(np.uint8)
        V = hsv[:, :, 2].astype(np.uint8)

        # 经验阈值：印刷紫红通常 S 高；铅笔灰黑通常 S 低且 V 偏低
        mask_pencil = (S < 90) & (V < 190)

        # 进一步抑制“细线印刷”：要求局部更暗（减少浅灰印刷线误检）
        # 用一个轻微的模糊后阈值
        V_blur = cv2.GaussianBlur(V, (5, 5), 0)
        mask_dark = (V_blur < 175)

        mask = (mask_pencil & mask_dark).astype(np.uint8) * 255
    else:
        # 灰度退化：只能做亮度阈值（不如彩色稳，但能跑）
        gray = roi.copy()
        gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, mask = cv2.threshold(gray_blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # --- 2) 形态学：去掉细小噪声、填补铅笔区域 ---
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=1)

    # --- 3) 得分：前景占比（更稳）；也可改“最大连通域占比” ---
    score = float(np.count_nonzero(mask)) / float(mask.size)

    return score

def option_fill_fused(opt_img):
    """
    融合判据：
    - 利用 score2 的“亮度占据”
    - 利用 structure 的“结构破坏”
    返回：越小越像被填涂
    """

    import cv2
    import numpy as np

    # ===== 1. score2（你原来的低分位数思路）=====
    gray = cv2.cvtColor(opt_img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # 稳定的低频亮度判据（保持你原有行为）
    p20 = np.percentile(gray, 20)

    # ===== 2. 结构判据 =====
    bin_img = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        21, 5
    )

    row_sum = np.sum(bin_img > 0, axis=1)
    structure_std = np.std(row_sum)

    # ===== 3. 融合（关键）=====
    # 思想：
    # - 真填涂：p20 低 + structure_std 小
    # - 印刷 B：p20 低 + structure_std 大
    # - 空白：p20 高 + structure_std 大

    # 归一化到相近量级（不追求精确）
    s_brightness = p20 / 255.0          # 越小越像涂
    s_structure  = structure_std / (w)  # 越小越像涂

    # AND 逻辑：两者都小，才小
    fused_score = s_brightness + s_structure

    return float(fused_score)


def judge_single_choice_refined_ratio(ratios, blank_th=0.3, multi_th=0.9):
    if max(ratios) < blank_th:
        return "blank"

    r_sorted = sorted(ratios, reverse=True)
    if r_sorted[1] >= multi_th:   # 第二大也达到“明显选中”
        return "invalid"

    best_idx = int(np.argmax(ratios))
    return "ABCD"[best_idx]



def judge_single_choice_refined_score(scores):
    """
    scores: 4 个 option_fill_score 的结果
    """
    import numpy as np

    scores = list(scores)
    sorted_scores = sorted(scores)

    best_idx = int(np.argmin(scores))

    # ===== blank 判定 =====
    # 圆内都很亮，说明没填
    if sorted_scores[0] > 200:
        return "blank"

    # ===== invalid 判定 =====
    # 最小值和第二小值差距不明显
    if sorted_scores[1] - sorted_scores[0] < 1:
       return "invalid"

    return "ABCD"[best_idx]



# =========================
# GUI 调用的唯一接口
# =========================
def grade_single_choice(rectified_img: np.ndarray, answer_key: list):
    """
    rectified_img : BGR 图像（np.ndarray）
    answer_key    : ['A','B','C',...]

    return:
    [
      {
        'qid': int,
        'pred': str,
        'gt': str,
        'correct': bool,
        'ratios': list[float]
      },
      ...
    ]
    """

    img = rectified_img
    H, W = img.shape[:2]

    # ===== ROI 参数 =====
    BIG_ROWS, BIG_COLS = 5, 4
    BIG_START_X = int(0.035 * W)
    BIG_START_Y = int(0.426 * H)
    BIG_W = int(0.18 * W)
    BIG_H = int(0.062 * H)
    BIG_GAP_X = int(0.051 * W)
    BIG_GAP_Y = int(0.0455 * H)

    SMALL_ROWS, SMALL_COLS = 4, 5
    SMALL_CELL_W_RATIO = 0.135
    SMALL_CELL_H_RATIO = 0.11
    SMALL_GAP_X_RATIO = 0.0852
    SMALL_GAP_Y_RATIO = 0.19

    # ===== 切分所有小格 =====
    cells = []
    for br in range(BIG_ROWS):
        for bc in range(BIG_COLS):
            bx1 = BIG_START_X + bc * (BIG_W + BIG_GAP_X)
            by1 = BIG_START_Y + br * (BIG_H + BIG_GAP_Y)

            for r in range(SMALL_ROWS):
                for c in range(SMALL_COLS):
                    cw = int(SMALL_CELL_W_RATIO * BIG_W)
                    ch = int(SMALL_CELL_H_RATIO * BIG_H)
                    gx = int(SMALL_GAP_X_RATIO * BIG_W)
                    gy = int(SMALL_GAP_Y_RATIO * BIG_H)

                    x1 = bx1 + c * (cw + gx)
                    y1 = by1 + r * (ch + gy)
                    x2 = x1 + cw
                    y2 = y1 + ch

                    if x2 > W or y2 > H:
                        continue

                    cells.append({
                        "big_row": br,
                        "big_col": bc,
                        "row_in_big": r,
                        "col_in_big": c,
                        "img": img[y1:y2, x1:x2].copy()
                    })

    # ===== 分组为题 =====
    grouped = defaultdict(list)
    for cell in cells:
        key = (cell["big_row"], cell["big_col"], cell["col_in_big"])
        grouped[key].append(cell)

    questions = []
    for cell_list in grouped.values():
        if len(cell_list) != 4:
            continue
        cell_list = sorted(cell_list, key=lambda x: x["row_in_big"])
        questions.append([c["img"] for c in cell_list])

    # ===== 判题 =====
    results = []
    for qid, imgs4 in enumerate(questions):
        if qid >= len(answer_key):
            break
        scores = [option_fill_score2(im) for im in imgs4]
        pred = judge_single_choice_refined_score(scores)

        gt = answer_key[qid]
        results.append({
            "qid": qid,
            "pred": pred,
            "gt": gt,
            "correct": pred == gt,
            "ratios": scores
        })

    return results
