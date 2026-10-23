"""相對地圖的終點誤差：扣掉地圖本身在目標處的偏差後，車子停的位置離目標多遠。

使用者是在建出來的地圖上點目標，而地圖是用建圖圈的 VIO 位姿建的，與真實世界有偏差。
所以真實座標下的終點誤差混入了「地圖本身偏多少」。這裡估計地圖在每個目標處的偏移：
  找建圖圈中（以初始對齊後的 VIO 位置）最接近目標的時刻 t*，
  偏移 = 真值(t*) − VIO(t*)，也就是地圖上該點在真實世界的實際位置差。
相對地圖誤差 = |車子最終真實位置 − (目標 + 偏移)|。
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def load_tum(path: Path) -> np.ndarray:
    return np.loadtxt(path)


def yaw_of_quat(q) -> float:
    x, y, z, w = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def align_to_start(slam: np.ndarray, start_xy_yaw) -> np.ndarray:
    """與 slam_tf_bridge 相同：第一筆位姿對齊到已知出發點（航向 + 平移）。回傳 (N, 2) 地圖座標。"""
    sx, sy, syaw = start_xy_yaw
    dyaw = syaw - yaw_of_quat(slam[0, 4:8])
    c, s = math.cos(dyaw), math.sin(dyaw)
    r = np.array([[c, -s], [s, c]])
    xy = slam[:, 1:3] @ r.T
    return xy - xy[0] + np.array([sx, sy])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="run_nav_sim.sh 的輸出目錄")
    args = parser.parse_args()
    run = args.run
    manifest = json.loads((run / "world.json").read_text(encoding="utf-8"))
    goals = json.loads((run / "goals_log.json").read_text(encoding="utf-8"))["results"]
    truth = load_tum(run / "truth.tum")
    slam = load_tum(run / "slam_base.tum")
    nav_start = goals[0]["start_s"]
    mapping = slam[slam[:, 0] < nav_start]
    vio_map = align_to_start(mapping, manifest["start_xy_yaw"])
    truth_at = lambda t: truth[int(np.clip(np.searchsorted(truth[:, 0], t), 0, len(truth) - 1)), 1:3]
    rows = []
    for g in goals:
        goal = np.array(g["goal"])
        k = int(np.argmin(np.linalg.norm(vio_map - goal, axis=1)))
        offset = truth_at(mapping[k, 0]) - vio_map[k]
        final = truth_at(g["end_s"])
        rows.append({"goal": g["goal"], "status": g["status"],
                     "world_error_m": round(float(np.linalg.norm(final - goal)), 3),
                     "map_offset_m": round(float(np.linalg.norm(offset)), 3),
                     "map_relative_error_m": round(float(np.linalg.norm(final - (goal + offset))), 3),
                     "nearest_mapping_pass_m": round(float(np.linalg.norm(vio_map[k] - goal)), 3)})
    ok = [r for r in rows if r["status"] == "succeeded"]
    summary = {"goals": rows,
               "map_relative_error_median_m": float(np.median([r["map_relative_error_m"] for r in ok])) if ok else None,
               "world_error_median_m": float(np.median([r["world_error_m"] for r in ok])) if ok else None,
               "within_0p2m_map_relative": sum(r["map_relative_error_m"] <= 0.2 for r in ok)}
    (run / "eval_nav_map_relative.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
