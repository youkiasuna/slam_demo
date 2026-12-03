"""相對地圖的終點誤差：扣掉地圖本身在目標處的偏差後，車子停的位置離目標多遠。

使用者是在建出來的地圖上點目標，而地圖是用建圖圈的位姿建的，與真實世界有偏差。
所以真實座標下的終點誤差混入了「地圖本身偏多少」。這裡估計地圖在每個目標處的偏移：
  找建圖圈中（地圖用的位置）最接近目標的時刻 t*，
  偏移 = 真值(t*) − 地圖用的位置(t*)，也就是地圖上該點在真實世界的實際位置差。
相對地圖誤差 = |車子最終真實位置 − (目標 + 偏移)|。

「地圖用的位置」（更新紀錄 084）：有 live_mapper 的建圖圈紀錄（lap_records.npz）時，用每張深度整合時的 base 位置
（map 座標）、照迴環重建同樣的修正（位姿圖節點依時間內插 / 線性分攤），就是地圖實際用的位姿。
沒有時退回舊做法：slam_base.tum（odom 座標）在起點對齊一次。建圖圈中 VIO 重啟時 odom 座標重設、重新錨定的 map → odom
不在這個檔裡，舊做法的偏移會差幾公尺（084：強制失效的 4 輪中位 1.82 m，用紀錄 0.13 m）。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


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


def corrected_record_xy(xy: np.ndarray, dist: np.ndarray, stamps: np.ndarray, loop: dict) -> np.ndarray:
    """live_mapper 建圖圈紀錄的 base xy 照迴環重建的修正左乘（和 live_mapper.on_loop_closed 一樣）。loop 為空時不修正。"""
    sys.path.insert(0, str(ROOT))
    from nav.posegraph import correction_matrix2, interpolate_corrections
    from nav.slam_tf_bridge import partial_loop_correction
    if "keyframes" in loop:
        nodes = np.array(loop["keyframes"], float)
        nodes = nodes[np.argsort(nodes[:, 0])]
        cs = [correction_matrix2(interpolate_corrections(nodes[:, 0], nodes[:, 1:], t)) for t in stamps]
    elif "center" in loop:
        total = max(float(dist[-1]), 1e-6)
        cs = [partial_loop_correction(loop["center"], loop["shift_xy"], loop["yaw"], min(d / total, 1.0)) for d in dist]
    else:
        return np.asarray(xy, float)
    return np.array([(c @ np.array([p[0], p[1], 0.0, 1.0]))[:2] for c, p in zip(cs, xy)])


def mapping_positions(run: Path, nav_start: float, start_xy_yaw) -> tuple[np.ndarray, np.ndarray, str]:
    """建圖圈地圖用的位置 (N, 2)、時間戳 (N,)、來源。"""
    rec = run / "lap_records.npz"
    if rec.exists():
        z = np.load(rec)
        loop = json.loads(str(z["loop"])) if "loop" in z.files else {}
        return corrected_record_xy(z["xy"], z["dist"], z["stamps"], loop), np.asarray(z["stamps"], float), "lap_records"
    slam = load_tum(run / "slam_base.tum")
    mapping = slam[slam[:, 0] < nav_start]
    return align_to_start(mapping, start_xy_yaw), mapping[:, 0], "slam_base"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="run_nav_sim.sh 的輸出目錄")
    args = parser.parse_args()
    run = args.run
    manifest = json.loads((run / "world.json").read_text(encoding="utf-8"))
    goals = json.loads((run / "goals_log.json").read_text(encoding="utf-8"))["results"]
    truth = load_tum(run / "truth.tum")
    map_xy, map_t, source = mapping_positions(run, goals[0]["start_s"], manifest["start_xy_yaw"])
    truth_at = lambda t: truth[int(np.clip(np.searchsorted(truth[:, 0], t), 0, len(truth) - 1)), 1:3]
    rows = []
    for g in goals:
        goal = np.array(g["goal"])
        k = int(np.argmin(np.linalg.norm(map_xy - goal, axis=1)))
        offset = truth_at(map_t[k]) - map_xy[k]
        final = truth_at(g["end_s"])
        rows.append({"goal": g["goal"], "status": g["status"],
                     "world_error_m": round(float(np.linalg.norm(final - goal)), 3),
                     "map_offset_m": round(float(np.linalg.norm(offset)), 3),
                     "map_relative_error_m": round(float(np.linalg.norm(final - (goal + offset))), 3),
                     "nearest_mapping_pass_m": round(float(np.linalg.norm(map_xy[k] - goal)), 3)})
    ok = [r for r in rows if r["status"] == "succeeded"]
    summary = {"goals": rows, "map_source": source,
               "map_relative_error_median_m": float(np.median([r["map_relative_error_m"] for r in ok])) if ok else None,
               "world_error_median_m": float(np.median([r["world_error_m"] for r in ok])) if ok else None,
               "within_0p2m_map_relative": sum(r["map_relative_error_m"] <= 0.2 for r in ok)}
    (run / "eval_nav_map_relative.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
