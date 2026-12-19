"""佔據格地圖上的 A* 全域路徑：實車導航（更新紀錄 128 的 4 個目標）錄影裡 Nav2 發布的 /plan。

Nav2 的全域規劃器是 NavFn，nav/config/nav2_params.yaml 設 use_astar: true，所以 /plan 就是 A* 算出的路徑。
每個目標取「開始導航後的第一條 /plan」（出發時規劃的路徑）；目標的起訖時間來自各次的 nav2.log。
/plan 的 frame 是 map，和地圖包同一個座標，直接疊上去。圖上不寫標題，標題由 tools/retitle_report_figs.py 加。

  pixi run python tools/plot_astar_plan.py outputs/fig_review/src/astar_plan_1216.png
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from mapping.occupancy import MapperParams  # noqa: E402
from tools.bag_utils import read_timed  # noqa: E402
from plot_real_nav import COLORS, MAP, NAMES, RUNS, goals_from_log  # noqa: E402
from make_simple_figs import setup_fonts  # noqa: E402


def plans(run: Path):
    """[(t, N×2 路徑)]"""
    out = []
    for _, t_ns, m in read_timed(run / "bag", ["/plan"]):
        if m.header.frame_id != "map" or not m.poses:
            continue
        out.append((t_ns * 1e-9, np.array([[p.pose.position.x, p.pose.position.y] for p in m.poses])))
    return out


def main() -> None:
    out = Path(sys.argv[1])
    setup_fonts()
    z, par = np.load(MAP), MapperParams()
    lo, res, origin = z["logodds"], float(z["resolution"]), z["origin_xy"]
    img = np.full(lo.shape, 0.80)
    img[lo <= par.free_threshold] = 1.0
    img[lo >= par.occupied_threshold] = 0.0
    extent = [origin[0], origin[0] + lo.shape[1] * res, origin[1], origin[1] + lo.shape[0] * res]

    fig, ax = plt.subplots(figsize=(16, 9))
    ax.imshow(img, cmap="gray", vmin=0, vmax=1, origin="lower", extent=extent, interpolation="nearest")
    shown, handles, i = [], [], 0
    for name in RUNS:
        run = ROOT / "outputs/real" / name
        ps = plans(run)
        for t0, _, goal, t1, ok in goals_from_log(run / "nav2.log"):
            inside = [(t, p) for t, p in ps if t0 <= t <= t1]
            t, path = inside[0]
            length = np.hypot(*np.diff(path, axis=0).T).sum()
            print(f"{NAMES[i]}：期間 /plan {len(inside)} 筆；第一條在開始後 {t - t0:.2f} s，{len(path)} 點、長 {length:.2f} m，"
                  f"終點離目標 {np.hypot(*(path[-1] - goal)):.2f} m")
            c = COLORS[i]
            ax.plot(*path.T, color=c, lw=3.5, zorder=4)
            ax.plot(*path[0], "o", color=c, ms=11, mec="white", mew=1.5, zorder=5)
            ax.plot(*goal, "*", color=c, ms=24, mec="black", zorder=6)
            handles.append(Line2D([], [], color=c, lw=3.5, label=f"{NAMES[i]}（{length:.1f} m）"))
            shown += [path, np.array([goal])]
            i += 1
    handles += [Line2D([], [], marker="o", ls="", color="#555555", mec="white", ms=12, label="出發位置"),
                Line2D([], [], marker="*", ls="", color="#555555", mec="black", ms=20, label="目標")]
    pts = np.vstack(shown)
    ax.set_xlim(pts[:, 0].min() - 1.2, pts[:, 0].max() + 1.2)
    ax.set_ylim(pts[:, 1].min() - 1.5, pts[:, 1].max() + 1.5)
    ax.set_aspect("equal")
    ax.set_xlabel("x（m）", fontsize=18)
    ax.set_ylabel("y（m）", fontsize=18)
    ax.tick_params(labelsize=15)
    ax.legend(handles=handles, fontsize=22, loc="upper left", bbox_to_anchor=(1.01, 1.0), handlelength=2.2, frameon=False)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight", pad_inches=0.15)
    print(out)


if __name__ == "__main__":
    main()
