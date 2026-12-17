"""報告用：模擬同一張畫面的深度並排（原圖、Gazebo 真值、DA3 老師、學生）與誤差圖。用之前存下的預測，不需要 GPU。

  pixi run python tools/plot_depth_side_by_side.py

真值只用在畫圖和評估。畫面取測試錄影（seed 42）有預測的畫面裡 1/6、1/2、5/6 的位置，不挑畫面。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

from bag_utils import read_messages
from plot_real_nav import FONT

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "outputs" / "runs" / "seed42_depth_smooth_20261023_185230"
# 016 表格用的兩組（VIO 尺度校正、1 秒視窗）
TEACHER, STUDENT = RUN / "depth_da3_w1_rescaled", RUN / "depth_student_v2s_rescaled"
NEAR, FAR, ERR_MAX = 0.2, 6.0, 0.5


def main() -> None:
    names = sorted({p.stem for p in TEACHER.glob("*.npy")} & {p.stem for p in STUDENT.glob("*.npy")}
                   & {p.stem for p in (RUN / "frames_depth").glob("*.png")}, key=int)
    picks = [names[len(names) * k // 6] for k in (1, 3, 5)]
    truth = {}
    for _, msg in read_messages(RUN / "bag", ["/sim/depth"]):
        ns = str(msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec)
        if ns in picks:
            truth[ns] = np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.step // 4)[:, : msg.width].copy()

    font_manager.fontManager.addfont(FONT)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=FONT).get_name(), "axes.unicode_minus": False})
    fig = plt.figure(figsize=(19.2, 8.6), dpi=100)
    grid = fig.add_gridspec(4, 6, height_ratios=[1, 1, 1, 0.07], wspace=0.03, hspace=0.04)
    axes = np.array([[fig.add_subplot(grid[r, c]) for c in range(6)] for r in range(3)])
    titles = ["原圖", "模擬真值", "DA3（老師）", "學生", "DA3 誤差", "學生誤差"]
    for row, ns in zip(axes, picks):
        gt = truth[ns]
        size = (gt.shape[1], gt.shape[0])
        rgb = cv2.cvtColor(cv2.imread(str(RUN / "frames_depth" / f"{ns}.png")), cv2.COLOR_BGR2RGB)
        preds = [cv2.resize(np.load(d / f"{ns}.npy").astype(np.float32), size, interpolation=cv2.INTER_NEAREST)
                 for d in (TEACHER, STUDENT)]
        valid = np.isfinite(gt) & (gt > 0.1) & (gt < 30)
        row[0].imshow(cv2.resize(rgb, size))
        for ax, d in zip(row[1:4], [gt] + preds):
            depth_im = ax.imshow(np.ma.masked_where(~(np.isfinite(d) & (d > 0)), d), cmap="turbo_r", vmin=NEAR, vmax=FAR)
        for ax, d in zip(row[4:], preds):
            err = np.abs(d - gt) / np.where(valid, gt, 1)
            err_im = ax.imshow(np.ma.masked_where(~(valid & (d > 0)), err), cmap="Greys", vmin=0, vmax=ERR_MAX)
            ok = valid & (d > 0)
            ax.text(0.03, 0.95, f"AbsRel {err[ok].mean():.3f}", transform=ax.transAxes, va="top", fontsize=13,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})
    for ax, t in zip(axes[0], titles):
        ax.set_title(t, fontsize=17)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    for im, cols, label, ticks in ((depth_im, slice(1, 4), "距離（m）：紅 = 近、藍 = 遠", [0.2, 1, 2, 3, 4, 5, 6]),
                                   (err_im, slice(4, 6), "相對誤差（越黑越差）", [0, 0.1, 0.2, 0.3, 0.4, 0.5])):
        cax = fig.add_subplot(grid[3, cols])
        box = cax.get_position()
        cax.set_position([box.x0 + 0.008, box.y0, box.width - 0.016, box.height])   # 兩條色標中間留空
        cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=ticks)
        cb.set_label(label, fontsize=14)
    out = ROOT / "report_assets" / "8_models" / "compare_depth_images.png"
    fig.savefig(out, bbox_inches="tight")
    print(out, picks)


if __name__ == "__main__":
    main()
