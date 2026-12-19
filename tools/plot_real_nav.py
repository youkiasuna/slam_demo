"""實車導航軌跡圖：地圖包 + 各目標期間的估計軌跡、目標點、到達 / 中止（更新紀錄 128 的 4 個目標）。

錄影裡的 /slam/odom 是里程座標；照 nav/slam_tf_bridge.py 的做法用 /reloc/anchor、/reloc/correction 換回地圖座標，
並用 nav2.log 記的出發位置核對（印出差距）。

  pixi run python tools/plot_real_nav.py      # 輸出 report_assets/3_trajectory/real_nav_1216.png
  pixi run python tools/plot_real_nav.py --plain OUT.png   # 報告版：不寫標題與備註、圖例放大（標題由 tools/retitle_report_figs.py 加）
"""
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mapping.occupancy import MapperParams  # noqa: E402
from nav.slam_tf_bridge import blend_correction, quat_to_matrix, rot_z, se3, yaw_of  # noqa: E402
from tools.bag_utils import read_timed  # noqa: E402

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
MAP = ROOT / "outputs/day_1208/mappkg_full093/map.npz"
RUNS = ["nav1216_20261216_153625", "nav1216d_20261216_160639"]
NAMES = ["目標 1", "目標 2", "返回出發點", "目標 3"]
COLORS = ["#1565c0", "#2e7d32", "#ef6c00", "#c62828"]
SMOOTHING = 0.5   # slam_tf_bridge 的 correction_smoothing 預設


def poses_in_map(run: Path):
    """[(t, x, y)]：只留錨定之後、定位沒有在恢復中的位姿。"""
    t_map, valid, state, out = None, False, "ok", []
    topics = ["/slam/odom", "/reloc/anchor", "/reloc/correction", "/vio_guard/state"]
    for topic, t_ns, m in read_timed(run / "bag", topics):
        if topic == "/vio_guard/state":
            if state == "ok" and m.data == "recovering":
                valid = False
            state = m.data
        elif topic == "/reloc/anchor":
            q, p = m.pose.orientation, m.pose.position
            t_map = se3(rot_z(yaw_of(quat_to_matrix(q))), (p.x, p.y, 0.0))
            valid = True
        elif topic == "/reloc/correction" and t_map is not None:
            q, p = m.pose.orientation, m.pose.position
            t_map = blend_correction(se3(quat_to_matrix(q), (p.x, p.y, 0.0)), SMOOTHING, t_map)
        elif topic == "/slam/odom" and valid:
            p = m.pose.pose.position
            x, y = (t_map @ np.array([p.x, p.y, 0.0, 1.0]))[:2]
            out.append((t_ns * 1e-9, float(x), float(y)))
    return np.array(out)


def goals_from_log(log: Path):
    """[(開始時間, 紀錄的出發位置, 目標, 結束時間, 是否到達)]"""
    goals, cur = [], None
    for line in log.read_text(errors="replace").splitlines():
        stamp = re.search(r"\[(\d{10}\.\d+)\]", line)
        m = re.search(r"Begin navigating from current location \(([-\d.]+), ([-\d.]+)\) to \(([-\d.]+), ([-\d.]+)\)", line)
        if m:
            v = [float(x) for x in m.groups()]
            cur = [float(stamp[1]), v[:2], v[2:]]
        elif cur and ("Goal succeeded" in line or "Goal failed" in line):
            goals.append((*cur, float(stamp[1]), "succeeded" in line))
            cur = None
    return goals


def main() -> None:
    font_manager.fontManager.addfont(FONT)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
    z, par = np.load(MAP), MapperParams()
    lo, res, origin = z["logodds"], float(z["resolution"]), z["origin_xy"]
    img = np.full(lo.shape, 0.80)
    img[lo <= par.free_threshold] = 1.0
    img[lo >= par.occupied_threshold] = 0.0
    extent = [origin[0], origin[0] + lo.shape[1] * res, origin[1], origin[1] + lo.shape[0] * res]

    fig, ax = plt.subplots(figsize=(16, 9))
    ax.imshow(img, cmap="gray", vmin=0, vmax=1, origin="lower", extent=extent, interpolation="nearest")
    shown, i = [np.zeros((1, 2))], 0
    for name in RUNS:
        run = ROOT / "outputs/real" / name
        poses = poses_in_map(run)
        for t0, logged, goal, t1, ok in goals_from_log(run / "nav2.log"):
            seg = poses[(poses[:, 0] >= t0) & (poses[:, 0] <= t1)][:, 1:]
            gap = np.hypot(*(seg[0] - logged))
            length = np.hypot(*np.diff(seg, axis=0).T).sum()
            print(f"{NAMES[i]}：{'到達' if ok else '中止'}，{t1 - t0:.1f} s，軌跡 {length:.2f} m，"
                  f"結束點離目標 {np.hypot(*(seg[-1] - goal)):.2f} m，起點和 nav2.log 差 {gap:.2f} m")
            c = COLORS[i]
            label = f"{NAMES[i]}：{'到達' if ok else '中止'}（{t1 - t0:.0f} 秒）"
            ax.plot(*seg.T, color=c, lw=3, label=label)
            ax.plot(*seg[0], "o", color=c, ms=8, mec="white")
            ax.plot(*goal, "*", color=c, ms=20, mec="black", zorder=5)
            if not ok:
                ax.plot(*seg[-1], "X", color=c, ms=17, mec="black", zorder=6)
            shown += [seg, np.array([goal])]
            i += 1
    pts = np.vstack(shown)
    ax.set_xlim(pts[:, 0].min() - 1.2, pts[:, 0].max() + 1.2)
    ax.set_ylim(pts[:, 1].min() - 1.5, pts[:, 1].max() + 1.5)
    ax.set_aspect("equal")
    ax.set_xlabel("x（m）")
    ax.set_ylabel("y（m）")
    plain = "--plain" in sys.argv
    if not plain:
        ax.set_title("實車自主導航 4 個目標（2026-12-16，系統估計的軌跡）", fontsize=17)
    ax.plot([], [], "o", color="#555555", label="出發位置")
    ax.plot([], [], "*", color="#555555", ms=14, label="目標")
    ax.plot([], [], "X", color="#555555", ms=11, label="中止位置")
    if plain:
        ax.legend(fontsize=22, loc="upper left", bbox_to_anchor=(1.01, 1.0), markerscale=1.3, handlelength=2.2)
        ax.tick_params(labelsize=14)
        ax.xaxis.label.set_size(16); ax.yaxis.label.set_size(16)
        out = Path(sys.argv[sys.argv.index("--plain") + 1])
    else:
        ax.legend(fontsize=13, loc="upper left", bbox_to_anchor=(1.01, 1.0))
        fig.text(0.99, 0.12, "出發位置不一定接在上一個目標後面：\n中間有遙控移動和重新定位。\n沒有定位真值。", ha="right", fontsize=11, color="#555555")
        out = ROOT / "report_assets/3_trajectory/real_nav_1216.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150, **({"bbox_inches": "tight", "pad_inches": 0.15} if plain else {}))
    print(out)


if __name__ == "__main__":
    main()
