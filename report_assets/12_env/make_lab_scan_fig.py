"""實驗室示意圖（Polycam 掃描）與地圖對掃描的疊圖。

輸入：tools/lab_scan_plan.py 的 plan_grid.npz、summary.json；tools/eval_map_vs_scan.py 的 aligned.npz、metrics.json。
輸出：report_assets/12_env/lab_scan_topview.png、map_vs_scan_overlay.png
用法：pixi run python report_assets/12_env/make_lab_scan_fig.py outputs/lab_scan/plan outputs/lab_scan/eval report_assets/12_env
      最後加 --plain：報告版，不寫標題、圖例放大（標題由 tools/retitle_report_figs.py 加）
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Patch

fm.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams["font.family"] = "Noto Sans CJK JP"

plan_dir, eval_dir, out = map(Path, sys.argv[1:4])
PLAIN = "--plain" in sys.argv
g = np.load(plan_dir / "plan_grid.npz")
top, res, org = g["top"], float(g["res"]), g["origin"]
summ = json.loads((plan_dir / "summary.json").read_text())
al = np.load(eval_dir / "aligned.npz")
met = json.loads((eval_dir / "metrics.json").read_text())
th, s, t, cen = float(al["th"]), float(al["s"]), al["t"], al["cen"]


def cw(xy):
    """順時針轉 90°（只為了版面，長邊橫放）：(x, y) → (y, −x)。"""
    xy = np.asarray(xy, float)
    return np.c_[xy[..., 1], -xy[..., 0]] if xy.ndim == 2 else np.array([xy[1], -xy[0]])


def cw_img(img, ext):
    """origin='lower' 的影像與 extent 一起順時針轉 90°。"""
    return np.swapaxes(img, 0, 1)[::-1], [ext[2], ext[3], -ext[1], -ext[0]]


def slam_to_scan(xy):
    c, si = np.cos(th), np.sin(th)
    return s * ((np.asarray(xy) - cen) @ np.array([[c, -si], [si, c]]).T) + t


# O1–O4：make_lab_map.py 在 SLAM 地圖上手動框的障礙區域，轉到掃描座標
MAN = [(-0.8, 1.75, 0.3, 2.85), (2.5, 3.75, 0.4, 3.0), (4.5, 6.1, 1.0, 3.4), (4.4, 5.8, -1.7, -0.4)]
H, W = top.shape[:2]
ext = [org[0], org[0] + W * res, org[1], org[1] + H * res]

fig, ax = plt.subplots(figsize=(10, 7.5), dpi=150)
top_r, ext = cw_img(top, ext)
ax.imshow(top_r, origin="lower", extent=ext, interpolation="nearest")
for j, (x0, x1, y0, y1) in enumerate(MAN, 1):
    q = cw(slam_to_scan([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]))
    ax.plot(q[:, 0], q[:, 1], color="#D9661F", lw=2)
    ax.text(q[:, 0].min() + 0.05, q[:, 1].max() + 0.08, f"O{j}", color="#D9661F", fontsize=13, fontweight="bold")
st = cw(slam_to_scan([(0.0, 0.0)]))[0]
ax.plot(*st, marker="*", ms=16, color="red")
ax.text(st[0] + 0.15, st[1] - 0.3, "出發點", color="red", fontsize=11)
# 比例尺 1 m
bx, by = ext[0] + 0.3, ext[2] + 0.3
ax.plot([bx, bx + 1], [by, by], color="k", lw=4)
ax.text(bx + 0.5, by + 0.12, "1 m", ha="center", fontsize=11)
ax.set_xlabel("（m）")
ax.set_ylabel("（m）")
ax.set_aspect("equal")
if not PLAIN:
    ax.set_title("實驗室俯視圖", fontsize=18, fontweight="bold")  # 掃描來源、高度範圍、天花板高寫在圖說與表 3.2-3
fig.tight_layout()
fig.savefig(out / "lab_scan_topview.png")
plt.close(fig)

ro, rf, obs, free = al["ro"], al["rf"], al["obs"], al["free"]
aorg = al["origin"]
from scipy import ndimage as ndi
obs_tol = ndi.binary_dilation(obs, iterations=int(met["tol_cells"]))
img = np.full(obs.shape + (3,), 1.0)
img[free] = (0.93, 0.93, 0.93)
img[obs] = (0.6, 0.6, 0.6)
img[rf & ~obs] = (0.75, 0.88, 1.0)
img[rf & obs] = (1.0, 0.75, 0.3)
img[ro & obs_tol] = (0.0, 0.25, 0.7)
img[ro & ~obs_tol] = (0.85, 0.1, 0.1)
ys, xs = np.nonzero(obs | free | ro | rf)
sl = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
e2 = [aorg[0] + xs.min() * res, aorg[0] + (xs.max() + 1) * res, aorg[1] + ys.min() * res, aorg[1] + (ys.max() + 1) * res]
fig, ax = plt.subplots(figsize=(10, 8.2), dpi=150)
img_r, e2 = cw_img(img[sl], e2)
ax.imshow(img_r, origin="lower", extent=e2, interpolation="nearest")
ax.legend(handles=[
    Patch(color=(0.0, 0.25, 0.7), label="地圖障礙，掃描也是障礙（±1 格）"),
    Patch(color=(0.85, 0.1, 0.1), label="地圖障礙，掃描不是障礙"),
    Patch(color=(0.75, 0.88, 1.0), label="地圖空地，掃描也是空地"),
    Patch(color=(1.0, 0.75, 0.3), label="地圖空地，掃描在 0.08–1.8 m 有東西" + ("" if PLAIN else "（對照俯視圖多在桌子範圍）")),
    Patch(color=(0.6, 0.6, 0.6), label="掃描障礙，地圖沒有標"),
], loc="upper center", bbox_to_anchor=(0.5, -0.08), fontsize=18 if PLAIN else 10, ncol=1 if PLAIN else 2, frameon=False,
   handlelength=2.0 if PLAIN else None, handleheight=1.0 if PLAIN else None)
ax.set_aspect("equal")
ax.set_xlabel("（m）")
ax.set_ylabel("（m）")
if not PLAIN:
    ax.set_title(f"12-17 地圖對齊掃描平面圖（地圖縮放 {met['scale']:.3f}、旋轉 {met['rot_deg']:.1f}°）", fontsize=11)
fig.tight_layout()
fig.savefig(out / "map_vs_scan_overlay.png", bbox_inches="tight", pad_inches=0.2)
print("ok")
