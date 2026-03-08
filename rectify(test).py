# %%
STATE = {}


# %%
import sys
sys.path.append(".")

import cv2
import numpy as np
import matplotlib.pyplot as plt

from preprocess import preprocess_answer_sheet, load_config
from geometry import warp_to_template


# %%
pre_cfg = load_config("configs/preprocess.yaml")
geo_cfg = load_config("configs/geometry.yaml")

STATE["pre_cfg"] = pre_cfg
STATE["geo_cfg"] = geo_cfg

print("✔ configs loaded")



# %%
original_path = "data/original.jpg"

orig_results = preprocess_answer_sheet(
    original_path,
    STATE["pre_cfg"]
)

assert orig_results["sheet_contour"] is not None, "❌ original 未检测到答题区域"

STATE["original_img"] = orig_results["original"]
STATE["A_original_contour"] = orig_results["sheet_contour"]

print("✔ preprocess(original) done")


# %%
current_path = "data/real1.jpg"

cur_results = preprocess_answer_sheet(
    current_path,
    STATE["pre_cfg"]
)

assert cur_results["sheet_contour"] is not None, "❌ current 未检测到答题区域"

STATE["current_img"] = cur_results["original"]
STATE["A_prime_contour"] = cur_results["sheet_contour"]

print("✔ preprocess(current) done")


# %%
def draw_contour(img, contour, color, thickness=4):
    vis = img.copy()
    cv2.drawContours(vis, [contour], -1, color, thickness)
    return vis

# original 中的 A
plt.figure(figsize=(5,8))
plt.imshow(
    draw_contour(
        STATE["original_img"],
        STATE["A_original_contour"],
        (0,255,0)
    )[..., ::-1]
)
plt.title("A in original (green)")
plt.axis("off")
plt.show()

# current 中的 A′
plt.figure(figsize=(5,8))
plt.imshow(
    draw_contour(
        STATE["current_img"],
        STATE["A_prime_contour"],
        (0,255,0)
    )[..., ::-1]
)
plt.title("A' in current (green)")
plt.axis("off")
plt.show()


# %%
from geometry import order_corners, quad_from_contour

A_original = order_corners(
    quad_from_contour(STATE["A_original_contour"])
)

STATE["geo_cfg"]["A_original"] = A_original

print("✔ A_original injected into geo_cfg")


# %%
required = [
    "current_img",
    "A_prime_contour",
    "geo_cfg"
]

for k in required:
    assert k in STATE, f"❌ 缺少 {k}"

warped, A_prime, B_prime, Q_inv = warp_to_template(
    image=STATE["current_img"],
    contour=STATE["A_prime_contour"],
    geo_cfg=STATE["geo_cfg"],
    original_img=STATE["original_img"]
)


STATE["warped"] = warped
STATE["A_prime"] = A_prime
STATE["B_prime"] = B_prime
STATE["Q_inv"] = Q_inv

print("✔ geometry warp done")


# %%
print(STATE["geo_cfg"])


# %%
vis = STATE["current_img"].copy()

cv2.polylines(
    vis,
    [STATE["A_prime"].astype(int)],
    True,
    (0,255,0),
    3
)

cv2.polylines(
    vis,
    [STATE["B_prime"].astype(int)],
    True,
    (0,0,255),
    4
)

plt.figure(figsize=(6,10))
plt.imshow(vis[..., ::-1])
plt.title("Green = A' , Red = B'")
plt.axis("off")
plt.show()

# %%
# 已有：Q, Q_inv, A_prime, B_prime

from geometry import (
    warp_by_Q_inv,
    transform_points,
    crop_by_rect
)

# 1️⃣ 畸形图（答题卡已拉正）
rectified_img = warp_by_Q_inv(
    STATE["current_img"],
    Q_inv
)

# 2️⃣ 框同步变换
A_rect = transform_points(STATE["A_prime"], Q_inv)
B_rect = transform_points(STATE["B_prime"], Q_inv)

# 用红框（整卡）做最小裁剪
rectified_crop, shift = crop_by_rect(
    rectified_img,
    B_rect
)

A_crop = shift(A_rect)
B_crop = shift(B_rect)

STATE["rectified_crop"] = rectified_crop
STATE["A_crop"] = A_crop
STATE["B_crop"] = B_crop

STATE["A_rect"] = A_rect
STATE["B_rect"] = B_rect


# %%
plt.figure(figsize=(6,10))
plt.imshow(STATE["rectified_crop"][..., ::-1])  # BGR -> RGB
plt.title("Rectified Answer Sheet")
plt.axis("off")
plt.show()

out_path = "output/rectified_answer_sheet.png"

cv2.imwrite(
    out_path,
    STATE["rectified_crop"]
)

print(f"Saved to {out_path}")



