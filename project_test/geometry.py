import cv2
import numpy as np


# ==============================
# 工具函数
# ==============================

def order_corners(pts):
    """
    将 4 个点排序为：
    [top-left, top-right, bottom-right, bottom-left]
    """
    pts = np.asarray(pts, dtype="float32")

    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)

    ordered = np.zeros((4, 2), dtype="float32")
    ordered[0] = pts[np.argmin(s)]        # top-left
    ordered[2] = pts[np.argmax(s)]        # bottom-right
    ordered[1] = pts[np.argmin(diff)]     # top-right
    ordered[3] = pts[np.argmax(diff)]     # bottom-left

    return ordered


def quad_from_contour(contour):
    """
    从 preprocess 得到的 contour 中提取四边形
    """
    peri = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.02 * peri, True)

    if len(approx) != 4:
        raise ValueError("答题区域轮廓不是四边形")

    return approx.reshape(4, 2)


# ==============================
# 核心几何模块
# ==============================

def warp_to_template(image, contour, geo_cfg, original_img):
    """
    严格按你的公式实现：

    A  = preprocess(original) 得到的答题区域
    A' = preprocess(current)  得到的答题区域

    Q  : A  -> A'
    P  : A  -> B
    B' = Q · P · Q^{-1} · A'

    参数
    ----
    image   : 当前输入图像（current）
    contour : preprocess 输出的答题区域轮廓（A'）
    geo_cfg : geometry.yaml 加载结果

    返回
    ----
    warped  : current 图像 warp 到模板坐标系的结果
    A_prime : 当前图像中的答题区域四点
    B_prime : 当前图像中的整卡四点（用于可视化）
    """

    # ========= Step 1：A'（当前图像中的答题区域） =========
    A_prime = order_corners(
        quad_from_contour(contour)
    )

    # ========= Step 2：A（original 图像中的答题区域） =========
    # ⚠️ 关键点：
    # A 必须来自 preprocess(original)
    # 你需要在调用本函数前，把 original 的 A 存入 geo_cfg

    if "A_original" not in geo_cfg:
        raise KeyError(
            "geo_cfg 中缺少 A_original，请将 preprocess(original) 的答题区域传入"
        )

    A = order_corners(
        np.asarray(geo_cfg["A_original"], dtype="float32")
    )

    # ========= Step 3：B（模板中的整张答题卡） =========
    h, w = original_img.shape[:2]

    B = np.array(
    [
        [0, 0],
        [w - 1, 0],
        [w - 1, h - 1],
        [0, h - 1],
    ],
    dtype="float32"
    )


    # ========= Step 4：计算 Q、P =========
    # Q : A -> A'
    Q = cv2.getPerspectiveTransform(A, A_prime)
    Q_inv = np.linalg.inv(Q)

    # P : A -> B（真实单应，不是比例）
    P = cv2.getPerspectiveTransform(A, B)

    # ========= Step 5：按公式计算 B' =========
    H_total = Q @ P @ Q_inv

    B_prime = cv2.perspectiveTransform(
        A_prime.reshape(-1, 1, 2),
        H_total
    ).reshape(4, 2)

    # ========= Step 6：warp 整张图 =========
    w = geo_cfg["output_size"]["width"]
    h = geo_cfg["output_size"]["height"]



    warped = cv2.warpPerspective(
        image,
        H_total,
        (w, h)
    )

    return warped, A_prime, B_prime, Q_inv

def warp_by_Q_inv(image, Q_inv):
    """
    对整张 current 图像应用 Q_inv
    得到“畸形图”，但答题卡被拉正
    """
    h, w = image.shape[:2]

    warped = cv2.warpPerspective(
        image,
        Q_inv,
        (w, h)
    )
    return warped

def transform_points(pts, H):
    """
    pts: (N, 2)
    H: 3x3 homography
    """
    pts = np.asarray(pts, dtype="float32").reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)

def auto_pad(image, pts_list, pad_value=0):
    """
    根据一组点（如 A_rect, B_rect）
    自动 padding 图像，保证全在正坐标
    """
    all_pts = np.vstack(pts_list)

    x_min, y_min = np.floor(all_pts.min(axis=0)).astype(int)
    x_max, y_max = np.ceil (all_pts.max(axis=0)).astype(int)

    pad_left   = max(0, -x_min)
    pad_top    = max(0, -y_min)
    pad_right  = max(0, x_max - image.shape[1])
    pad_bottom = max(0, y_max - image.shape[0])

    padded = cv2.copyMakeBorder(
        image,
        pad_top, pad_bottom,
        pad_left, pad_right,
        cv2.BORDER_CONSTANT,
        value=pad_value
    )

    def shift(pts):
        return pts + np.array([pad_left, pad_top])

    return padded, shift

def crop_by_rect(image, rect):
    """
    根据整卡矩形做最小裁剪，不缩放，不降分辨率
    """
    rect = rect.astype(int)

    x_min = rect[:, 0].min()
    y_min = rect[:, 1].min()
    x_max = rect[:, 0].max()
    y_max = rect[:, 1].max()

    cropped = image[y_min:y_max, x_min:x_max]

    def shift(pts):
        return pts - np.array([x_min, y_min])

    return cropped, shift
