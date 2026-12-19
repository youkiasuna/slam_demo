"""報告用的三張精簡圖：運作模式、定位方法比較、資料時序。

組員覺得原本的 C_模式運作矩陣、D_定位速度與誤差、timing_sequence 太複雜，這裡重畫成精簡版：
  mode_matrix_simple.png    4 種狀態 × 7 個模組，格子不寫字（資料取自 tools/plot_process_figs.py 的 MODE_ROWS）
  loc_compare_simple.png    5 種方法在強／弱激勵的平均 ATE（資料取自 plot_process_figs.py 的 LOC，紀錄 058）
  timing_simple.png         4 條資料流的時序（數字取自 report_assets/12_env/make_timing.py）
圖上不寫標題，標題由 tools/retitle_report_figs.py 加。字型：中文微軟正黑體（沒有就用 Noto Sans CJK TC），英數 Times New Roman（沒有就用 Liberation Serif，等寬）；
有 paper/fonts/msjh.ttc、times.ttf 時改用它們。

  pixi run python tools/make_simple_figs.py [輸出資料夾，預設 outputs/fig_review/src]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))


def setup_fonts():
    """英數用 Times New Roman（沒有就用 Liberation Serif），中文用微軟正黑體（沒有就用 Noto Sans CJK TC）。"""
    fams = []
    for path, fallback in ((ROOT / "paper/fonts/times.ttf", "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf"),
                           (ROOT / "paper/fonts/msjh.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")):
        p = path if path.exists() else Path(fallback)
        fm.fontManager.addfont(str(p))
        name = fm.FontProperties(fname=str(p)).get_name()
        fams.append("Noto Sans CJK TC" if "Noto Sans CJK" in name else name)  # ttc 第一個是 JP，改用台灣字形
    plt.rcParams["font.family"] = fams
    plt.rcParams["mathtext.fontset"] = "stix"
    return fams


INK = "#14213D"
BLUE = "#2f6fb5"
LIGHT = "#b9d3ef"
EMPTY = "#f1f1f1"
ORANGE = "#D9661F"
RED = "#c62828"
FS = 22   # 圖寬 12 吋、150 dpi，放進報告 600 px 寬時約 12 pt


def mode_matrix(out):
    from plot_process_figs import MODE_ROWS, MODE_COLS
    # 精簡：建圖圈與迴環修正合成「建新地圖」，拿掉自動補掃、只錄影＋自動駕駛兩欄，
    # 拿掉一直開著的「手機相機＋IMU」與只在看畫面模式用的列。
    cols = [("建新地圖", [0, 1]), ("開機定位", [2]), ("自主導航", [3]), ("VIO 失效時", [5])]
    keep = {"VIO（OpenVINS）": "定位（VIO）", "DA3 深度": "單目深度", "佔據格建圖": "佔據格建圖",
            "外觀迴環": "迴環修正", "重新定位": "重新定位", "Nav2 導航": "Nav2 導航", "安全監控": "安全監控"}
    rows = [(keep[n], cells) for n, cells in MODE_ROWS if n in keep]
    fill = {2: BLUE, 1: LIGHT, 0: EMPTY}
    nr, nc = len(rows), len(cols)
    fig, ax = plt.subplots(figsize=(12, 8.2), dpi=150)
    for r, (name, cells) in enumerate(rows):
        y = nr - r - 1
        for c, (cname, idx) in enumerate(cols):
            v = max(cells[i][0] for i in idx)
            ax.add_patch(FancyBboxPatch((c + 0.07, y + 0.1), 0.86, 0.8, boxstyle="round,pad=0,rounding_size=0.1",
                                        fc=fill[v], ec="white", lw=1))
        ax.text(-0.15, y + 0.5, name, ha="right", va="center", fontsize=FS)
    for c, (cname, _) in enumerate(cols):
        ax.text(c + 0.5, nr + 0.2, cname, ha="center", va="bottom", fontsize=FS + 1, weight="bold",
                color=RED if "失效" in cname else INK)
    for i, (v, lab) in enumerate(((2, "運作"), (1, "部分運作"), (0, "不運作"))):
        x = 0.1 + i * 1.35
        ax.add_patch(Rectangle((x, -0.95), 0.32, 0.5, fc=fill[v], ec="#999999"))
        ax.text(x + 0.42, -0.7, lab, va="center", fontsize=FS)
    ax.set_xlim(-1.75, nc + 0.05)
    ax.set_ylim(-1.15, nr + 0.95)
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(out / "mode_matrix_simple.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def loc_compare(out):
    from plot_process_figs import LOC
    names = [f"{n}\n{ms} ms／張" for n, ms, *_ in LOC]
    strong = [np.mean(s) for _, _, s, _, _ in LOC]
    weak = [None if w is None else np.mean(w) for _, _, _, w, _ in LOC]
    y = np.arange(len(LOC))[::-1]
    h = 0.36
    fig, ax = plt.subplots(figsize=(12, 7.6), dpi=150)
    XMAX = 1.3
    ax.barh(y + h / 2, strong, h, color=BLUE, label="強激勵（車子晃動明顯）")
    for yy, v in zip(y, strong):
        ax.text(v + 0.015, yy + h / 2, f"{v:.2f}", va="center", fontsize=FS - 2)
    for yy, v in zip(y, weak):
        if v is None:
            ax.barh(yy - h / 2, XMAX, h, color="#fbe3e1", hatch="//", edgecolor=RED, lw=0)
            ax.text(0.03, yy - h / 2, "發散（3 次都失敗）", va="center", fontsize=FS - 2, color=RED, weight="bold",
                    bbox=dict(fc="white", ec="none", pad=1.5))
        else:
            ax.barh(yy - h / 2, v, h, color=ORANGE)
            ax.text(v + 0.015, yy - h / 2, f"{v:.2f}", va="center", fontsize=FS - 2)
    ax.set_yticks(y, names, fontsize=FS - 1)
    for lab, (_, _, _, _, ours) in zip(ax.get_yticklabels(), LOC):
        if ours:
            lab.set_color(RED); lab.set_fontweight("bold")
    ax.set_xlim(0, XMAX)
    ax.set_xlabel("軌跡誤差 ATE（m，3 個場景平均，越小越好）", fontsize=FS)
    ax.tick_params(axis="x", labelsize=FS - 2)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="強激勵（車子晃動明顯）"), Patch(color=ORANGE, label="弱激勵（平穩行駛）")],
              fontsize=FS - 1, loc="lower right", frameon=False)
    ax.grid(axis="x", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "loc_compare_simple.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def timing(out):
    # 數字同 report_assets/12_env/make_timing.py：相機 15 Hz（每 67 ms）、影像傳到電腦中位 56 ms、
    # OpenVINS 約 38 Hz（每 26 ms）、DA3 約 4.8 Hz（每 208 ms 取一張，推論約 50 ms，模擬量測）、Nav2→馬達 20 Hz（每 50 ms）。
    T = 420
    lanes = [("相機", "15 Hz"), ("定位 OpenVINS", "38 Hz"), ("單目深度 DA3", "4.8 Hz"), ("控制指令 → 馬達", "20 Hz")]
    ys = {i: len(lanes) - i for i in range(len(lanes))}
    fig, ax = plt.subplots(figsize=(12, 5.6), dpi=150)
    for t in range(0, T, 67):
        ax.plot([t, t], [ys[0] - 0.22, ys[0] + 0.22], color=INK, lw=3)
    for t in range(42, T, 26):
        ax.plot([t, t], [ys[1] - 0.18, ys[1] + 0.18], color=INK, lw=2)
    for t0 in (123, 331):
        ax.add_patch(Rectangle((t0, ys[2] - 0.2), 50, 0.4, color=ORANGE))
    ax.text(123 + 25, ys[2] + 0.3, "每張約 50 ms", ha="center", fontsize=FS - 2)
    for t in range(12, T, 50):
        ax.plot([t], [ys[3]], "s", ms=11, color=INK)
    ax.annotate("", xy=(67 + 56, ys[1] + 0.28), xytext=(67, ys[0] - 0.28),
                arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2.5, mutation_scale=22))
    ax.text(67 + 64, ys[0] - 0.42, "影像傳到電腦約 56 ms", color=ORANGE, fontsize=FS - 2, va="center")
    ax.set_yticks([ys[i] for i in range(len(lanes))], [f"{a}（{b}）" for a, b in lanes], fontsize=FS - 1)
    ax.set_xlim(-8, T)
    ax.set_ylim(0.4, len(lanes) + 0.6)
    ax.set_xlabel("時間（ms）", fontsize=FS)
    ax.tick_params(axis="x", labelsize=FS - 2)
    ax.tick_params(axis="y", length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "timing_simple.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main():
    out = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "outputs/fig_review/src")
    out.mkdir(parents=True, exist_ok=True)
    print("字型", setup_fonts())
    mode_matrix(out)
    loc_compare(out)
    timing(out)
    print("ok", out)


if __name__ == "__main__":
    main()
