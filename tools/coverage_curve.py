#!/usr/bin/env python3
"""覆蓋面積曲線（更新紀錄 168）：用建圖圈存下的深度紀錄（lap_records.npz）離線重建地圖，看「看過的面積」怎麼增加。

  pixi run python tools/coverage_curve.py --out outputs/analysis_coverage 名稱=outputs/real/<run> [名稱=<run> …]

看過的面積 = 佔據格中判定為可通行或障礙的格子 × 格子面積。參數和實車即時建圖相同（run_real.sh：最遠 1.5 m、
0.05 m 格、車身半徑 0.2 m），位姿套用該輪的迴環修正（和建圖圈完成後的地圖相同）。距離和面積都是系統估計，沒有真值。
只有按過「建圖圈完成」的輪次有 lap_records.npz。自動駕駛時段取自 auto_drive.log。
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mapping.occupancy import GridSpec, MapperParams, OccupancyMapper  # noqa: E402
from nav.live_mapper import record_intrinsics, replay_records  # noqa: E402
from nav.posegraph import correction_matrix2, interpolate_corrections  # noqa: E402
from nav.slam_tf_bridge import partial_loop_correction  # noqa: E402

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
COLORS = ["#257de0", "#f47230", "#00b894"]


def auto_intervals(run: Path) -> list[tuple[float, float]]:
    log = run / "auto_drive.log"
    if not log.exists():
        return []
    out, start = [], None
    for t, state in re.findall(r"\[(\d+\.\d+)\] \[auto_drive\]: 狀態：\S+ → (\S+)", log.read_text()):
        if state == "running":
            start = float(t) if start is None else start
        elif start is not None:
            out.append((start, float(t)))
            start = None
    return out


def curve(run: Path, step_s: float = 1.0, correct: bool = True):
    """回傳 dict：t（秒）、dist（m）、area（m²）、auto（該時刻是否自動駕駛）。"""
    z = np.load(run / "lap_records.npz")
    depth, poses, xy, dist, stamps = z["depth"], z["t_map_cam"], z["xy"], z["dist"], z["stamps"]
    intr = tuple(float(v) for v in z["intrinsics"])
    record_intrinsics(intr)     # 內參格式不對時早點失敗
    loop = json.loads(str(z["loop"])) if correct else None
    mapper = OccupancyMapper(GridSpec(0.05, (-10.0, -10.0), (400, 400)), MapperParams(max_range=1.5))
    intervals = auto_intervals(run)
    rows = {"t": [], "dist": [], "area": [], "auto": []}
    i, n = 0, len(stamps)
    while i < n:
        j = i + 1
        while j < n and stamps[j] - stamps[i] < step_s:
            j += 1
        replay_records(mapper, [(depth[k], poses[k], xy[k], dist[k], stamps[k]) for k in range(i, j)], intr, 0.2,
                       correction_of(loop, float(dist[-1])) if loop else None)
        last = j - 1
        rows["t"].append(float(stamps[last] - stamps[0]))
        rows["dist"].append(float(dist[last]))
        rows["area"].append(float(np.count_nonzero(mapper.grid() != -1)) * 0.05**2)
        rows["auto"].append(any(a <= stamps[last] <= b for a, b in intervals))
        i = j
    return rows


def correction_of(d: dict, total: float):
    """和 live_mapper.on_loop_closed 相同的迴環修正。"""
    if "keyframes" in d:
        nodes = np.array(d["keyframes"], float)
        nodes = nodes[np.argsort(nodes[:, 0])]
        return lambda _dist, stamp: correction_matrix2(interpolate_corrections(nodes[:, 0], nodes[:, 1:], stamp))
    return lambda dist, _stamp: partial_loop_correction(d["center"], d["shift_xy"], d["yaw"], min(dist / total, 1.0))


def plot(runs: dict[str, dict], out: Path) -> None:
    if Path(FONT).exists():
        font_manager.fontManager.addfont(FONT)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), sharey=True)
    for ax, key, label in zip(axes, ("t", "dist"), ("建圖經過時間（秒）", "行駛路徑長（公尺，系統估計）")):
        for (name, r), color in zip(runs.items(), COLORS):
            x, y, a = np.array(r[key]), np.array(r["area"]), np.array(r["auto"])
            ax.plot(x, y, color=color, lw=1.2, ls=(0, (2, 2)))                  # 非自動駕駛：虛線
            ax.plot(x, np.where(a, y, np.nan), color=color, lw=2.6, label=name)  # 自動駕駛：實線
            ax.plot(x[-1], y[-1], "o", color=color, ms=8, mec="white", mew=2)
            ax.annotate(f"{y[-1]:.1f} m²", (x[-1], y[-1]), textcoords="offset points", xytext=(-4, 9),
                        ha="right", fontsize=11, color="#333333")
        ax.set_xlabel(label, fontsize=12)
        ax.grid(color="#e5e5e5", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(bottom=0)
        ax.set_xlim(left=0)
    axes[0].set_ylabel("看過的面積（m²）", fontsize=12)
    axes[0].legend(fontsize=11, loc="lower right", frameon=False)
    fig.suptitle("實車建圖：看過的面積（各 1 次，起點與條件不同，沒有真值）", fontsize=15)
    fig.text(0.01, 0.01, "實線 = 自動駕駛中；虛線 = 手動或停車。", fontsize=10, color="#555555")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(out, dpi=150)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="名稱=執行資料夾")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runs = {}
    for spec in args.runs:
        name, _, path = spec.partition("=")
        run = Path(path)
        if not (run / "lap_records.npz").exists():
            print(f"跳過 {name}：{run} 沒有 lap_records.npz（沒按過建圖圈完成）")
            continue
        r = runs[name] = curve(run)
        with open(args.out / f"{run.name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_s", "dist_m", "area_m2", "auto"])
            w.writerows(zip((f"{v:.1f}" for v in r["t"]), (f"{v:.2f}" for v in r["dist"]),
                            (f"{v:.2f}" for v in r["area"]), (int(v) for v in r["auto"])))
        area, t, d, a = (np.array(r[k]) for k in ("area", "t", "dist", "auto"))
        reach = {q: int(np.argmax(area >= q * area[-1])) for q in (0.5, 0.75, 0.9)}
        print(f"{name}：{t[-1]:.0f} s（自動 {a.sum():.0f} s）、{d[-1]:.1f} m、{area[-1]:.1f} m²；"
              + "、".join(f"達本輪 {int(q * 100)}%：{t[i]:.0f} s / {d[i]:.1f} m" for q, i in reach.items())
              + "；" + "、".join(f"走 {m} m 時 {np.interp(m, d, area):.1f} m²" for m in (5, 10, 20) if m <= d[-1]))
    if not runs:
        return 1
    plot(runs, args.out / "coverage.png")
    print(args.out / "coverage.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
