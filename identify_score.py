
# identify_score.py
# 干净版：仅供 GUI 调用，不包含任何脚本执行、imshow、print

import cv2
import numpy as np
from collections import defaultdict


def option_fill_score(opt_img):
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


def judge_single_choice_refined(scores):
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
        scores = [option_fill_score(im) for im in imgs4]
        pred = judge_single_choice_refined(scores)

        gt = answer_key[qid]
        results.append({
            "qid": qid,
            "pred": pred,
            "gt": gt,
            "correct": pred == gt,
            "ratios": scores
        })

    return results
