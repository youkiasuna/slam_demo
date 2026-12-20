"""更新紀錄 080 / 081 的「地圖一致性：車身外框掃過的格子」比例，用現存檔案重算（嘗試）。

定義（照紀錄 080 §6 的標題）：沿車子走過的軌跡掃車身外框（nav2 footprint ±0.21 × ±0.16 m），
統計被掃到的格子在地圖上是障礙 / 未知 / 空地各占多少。

輸入：outputs/real/calib1202_20261202_204955/offline_map/<run>/{map.pgm, map.yaml}
軌跡兩種（都試）：
  tum  : <run>/slam_base.tum（pose_logger 記的 /slam/odom：odom → base_link，沒有套迴環修正）
  lap  : <run>/lap_records.npz 的 t_map_cam（live_mapper 整合每張深度時用的相機位姿，map 座標；只有 r3_loop081d 有）
用法：.pixi/envs/default/bin/python report_evidence/tools/recompute_loop_swept_area.py   （從專案根目錄）
輸出：report_evidence/experiment_results/loop_closure/swept_area_recompute.csv 並印出表格。
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
from PIL import Image

BASE = Path("outputs/real/calib1202_20261202_204955/offline_map")
OUT = Path("report_evidence/experiment_results/loop_closure/swept_area_recompute.csv")
HALF_X, HALF_Y, RES, ORIGIN, N = 0.21, 0.16, 0.05, -10.0, 400   # map.yaml: resolution 0.05, origin -10 -10, 400×400


def tum_poses(path: Path):
    rows = [list(map(float, ln.split())) for ln in path.read_text().splitlines() if ln.strip()]
    a = np.array(rows)
    q = a[:, 4:8]
    yaw = np.arctan2(2 * (q[:, 3] * q[:, 2] + q[:, 0] * q[:, 1]), 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2))
    return a[:, 1], a[:, 2], yaw


def lap_poses(path: Path):
    z = np.load(path, allow_pickle=True)
    T = z["t_map_cam"]
    fwd = T[:, :2, 2]                      # 相機光軸（z）在 map 的方向，取平面分量當車頭方向
    return T[:, 0, 3], T[:, 1, 3], np.arctan2(fwd[:, 1], fwd[:, 0])


def swept_fractions(im: np.ndarray, x, y, yaw) -> dict:
    gx = np.arange(-HALF_X, HALF_X + 1e-9, RES / 2)
    gy = np.arange(-HALF_Y, HALF_Y + 1e-9, RES / 2)
    px, py = np.meshgrid(gx, gy)
    px, py = px.ravel(), py.ravel()
    cells = set()
    for xi, yi, th in zip(x, y, yaw):
        c, s = math.cos(th), math.sin(th)
        wx, wy = xi + c * px - s * py, yi + s * px + c * py
        col = np.floor((wx - ORIGIN) / RES).astype(int)
        row = N - 1 - np.floor((wy - ORIGIN) / RES).astype(int)    # pgm 第 0 列是最上面（y 最大）
        ok = (col >= 0) & (col < N) & (row >= 0) & (row < N)
        cells.update(zip(row[ok].tolist(), col[ok].tolist()))
    rr = np.array([r for r, _ in cells]); cc = np.array([c for _, c in cells])
    v = im[rr, cc]
    n = len(v)
    return {"cells": n, "obstacle_pct": 100 * (v == 0).sum() / n, "unknown_pct": 100 * (v == 205).sum() / n, "free_pct": 100 * (v == 254).sum() / n}


def main() -> None:
    out = []
    for run in ("r3_full", "r3_loop081d"):
        im = np.array(Image.open(BASE / run / "map.pgm"))
        for src, fn in (("tum", lambda: tum_poses(BASE / run / "slam_base.tum")),
                        ("lap", lambda: lap_poses(BASE / run / "lap_records.npz"))):
            try:
                x, y, yaw = fn()
            except FileNotFoundError:
                continue
            r = swept_fractions(im, x, y, yaw)
            out.append({"run": run, "trajectory": src, "poses": len(x), **{k: round(v, 1) if isinstance(v, float) else v for k, v in r.items()}})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader(); w.writerows(out)
    for r in out:
        print(r)


if __name__ == "__main__":
    main()
