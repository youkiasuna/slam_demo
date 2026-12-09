"""導航評估：用 Gazebo 真值軌跡與場景清單計算碰撞、最小間距、終點誤差。

  collision_samples   車體（矩形）與牆或障礙物重疊的真值樣本數
  min_clearance_m     車體到最近障礙物／牆的最小距離
  goal_error_m        每個目標結束時，真實位置與目標的距離（Nav2 以 SLAM 位姿判定到達，這裡用真值檢查）
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

FOOTPRINT_HALF = (0.20, 0.15)   # 含輪子的車體半長、半寬（m）


def load_tum(path: Path) -> np.ndarray:
    return np.loadtxt(path)


def yaw_from_quat(qx, qy, qz, qw):
    return np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


def footprint_box(manifest: dict | None) -> tuple[float, float, float]:
    """車身矩形 (後緣 x, 前緣 x, 半寬)：場景清單有實車 footprint（110 實際場地）就用它，否則用模擬車的 FOOTPRINT_HALF。"""
    fp = (manifest or {}).get("footprint")
    if fp:
        return min(p[0] for p in fp), max(p[0] for p in fp), max(abs(p[1]) for p in fp)
    return -FOOTPRINT_HALF[0], FOOTPRINT_HALF[0], FOOTPRINT_HALF[1]


def footprint_points(x: float, y: float, yaw: float, step: float = 0.05, box=None) -> np.ndarray:
    x0, x1, hy = box if box is not None else footprint_box(None)
    xs = np.arange(x0, x1 + 1e-9, step)
    ys = np.arange(-hy, hy + 1e-9, step)
    edge = np.concatenate([np.stack([xs, np.full_like(xs, -hy)], 1), np.stack([xs, np.full_like(xs, hy)], 1),
                           np.stack([np.full_like(ys, x0), ys], 1), np.stack([np.full_like(ys, x1), ys], 1)])
    c, s = math.cos(yaw), math.sin(yaw)
    return edge @ np.array([[c, s], [-s, c]]) + (x, y)


def clearance(points: np.ndarray, manifest: dict) -> float:
    """點集到最近障礙物（矩形）或牆內側面的最小距離；重疊時為負值。"""
    inner = manifest["room_half_m"] - 0.1
    d_wall = np.min(inner - np.abs(points), axis=1)
    best = d_wall.min()
    for o in manifest["obstacles"]:
        dx = np.abs(points[:, 0] - o["x"]) - o["sx"] / 2
        dy = np.abs(points[:, 1] - o["y"]) - o["sy"] / 2
        outside = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0))
        inside = np.minimum(np.maximum(dx, dy), 0)
        best = min(best, float((outside + inside).min()))
    return float(best)


def evaluate(truth: np.ndarray, manifest: dict, goals: list[dict], stride: int = 5) -> dict:
    yaw = yaw_from_quat(truth[:, 4], truth[:, 5], truth[:, 6], truth[:, 7])
    box = footprint_box(manifest)
    clearances = np.array([clearance(footprint_points(truth[k, 1], truth[k, 2], yaw[k], box=box), manifest)
                           for k in range(0, len(truth), stride)])
    per_goal = []
    replaced = [g for g in goals if g["status"] == "replaced"]   # 互動模式被新目標取代的，不算成敗（更新紀錄 053）
    goals = [g for g in goals if g["status"] != "replaced"]
    for g in goals:
        k = int(np.clip(np.searchsorted(truth[:, 0], g["end_s"]), 0, len(truth) - 1))
        err = float(math.dist(truth[k, 1:3], g["goal"]))
        item = {"goal": g["goal"], "status": g["status"], "duration_s": round(g["end_s"] - g["start_s"], 2),
                "goal_error_m": round(err, 3)}
        if "goal_yaw" in g:   # 互動模式指定了朝向
            item["yaw_error_deg"] = round(math.degrees(abs(math.remainder(yaw[k] - g["goal_yaw"], 2 * math.pi))), 1)
        per_goal.append(item)
    return {
        "collision_samples": int((clearances < 0).sum()),
        "samples_checked": int(len(clearances)),
        "min_clearance_m": float(clearances.min()),
        "goals_succeeded": sum(g["status"] == "succeeded" for g in goals),
        "goals_total": len(goals),
        "goals_replaced": len(replaced),
        "goals_within_0p2m": sum(p["goal_error_m"] <= 0.2 for p in per_goal),
        "goals": per_goal,
        "path_length_m": float(np.linalg.norm(np.diff(truth[:, 1:3], axis=0), axis=1).sum()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--goals-log", type=Path, required=True, help="nav/run_goals.py 的輸出")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    goals = json.loads(args.goals_log.read_text(encoding="utf-8"))["results"]
    truth = load_tum(args.truth)
    if goals and goals[0]["start_s"] > 0:
        truth = truth[truth[:, 0] >= goals[0]["start_s"]]   # 只評估導航期間
    report = evaluate(truth, manifest, goals)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
