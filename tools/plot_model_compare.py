"""報告用：深度老師（DA3）和學生模型的比較圖。數字抄自更新紀錄 016（模擬）與 089（實車貼紙量距）。

  pixi run python tools/plot_model_compare.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from plot_real_nav import FONT

ROOT = Path(__file__).resolve().parents[1]
TEACHER, STUDENT, INK, MUTED = "#2a78d6", "#eb6834", "#1d2330", "#667085"
SIM = (0.095, 0.089)                                   # AbsRel：老師、學生（種子 0）
DIST = ["< 0.75", "0.75–1.25", "1.25–2", "2–3", "3–6"]
REAL = ([14, 15, 10, -7, -10], [79, 41, 9, -11, -24])   # 誤差 %：DA3 原始、學生原始


def main() -> None:
    font_manager.fontManager.addfont(FONT)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=FONT).get_name(), "axes.unicode_minus": False,
                         "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": MUTED})
    fig, (a, b) = plt.subplots(1, 2, figsize=(16, 7.2), dpi=150, gridspec_kw={"width_ratios": [1, 2.6], "wspace": 0.18})
    for ax in (a, b):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, labelsize=15)
        ax.grid(axis="y", color="#e4e7ec")
        ax.set_axisbelow(True)

    a.bar([0, 1], SIM, 0.55, color=[TEACHER, STUDENT])
    for x, v in enumerate(SIM):
        a.text(x, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=20)
    a.set_xticks([0, 1], ["DA3\n（老師）", "學生"])
    a.set_ylim(0, 0.115)
    a.set_title("模擬：AbsRel（越小越好）\n學生略好", fontsize=18, pad=14, linespacing=1.6)

    w = 0.38
    for k, (vals, color, name) in enumerate(zip(REAL, (TEACHER, STUDENT), ("DA3（老師，實車採用）", "學生"))):
        xs = [i + (k - 0.5) * (w + 0.02) for i in range(len(DIST))]
        b.bar(xs, vals, w, color=color, label=name)
        for x, v in zip(xs, vals):
            b.text(x, v + (1.5 if v >= 0 else -1.5), f"{v:+d}%", ha="center", va="bottom" if v >= 0 else "top", fontsize=14)
    b.axhline(0, color=INK, lw=1)
    b.set_xticks(range(len(DIST)), [f"{d} m" for d in DIST])
    b.set_ylim(-36, 92)
    b.yaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%" if v else "0")
    b.set_title("實車：和貼紙量到的距離比（0 最好，正 = 估太遠）\n1.25 m 內學生差很多", fontsize=18, pad=14, linespacing=1.6)
    b.legend(frameon=False, fontsize=15, loc="upper right")

    fig.text(0.125, 0.005, "模擬：seed 42、1131 張、VIO 尺度校正後。實車：12-08 一段錄影、模型原始輸出。兩邊的指標不同，不能互相比數字。",
             fontsize=13, color=MUTED)
    out = ROOT / "report_assets" / "8_models" / "compare_depth.png"
    fig.savefig(out, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
