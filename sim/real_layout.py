"""實車場地 → 模擬場景的版面（更新紀錄 110）：實車地圖包的障礙格轉成方塊、建圖圈的實際軌跡轉成路線。

輸入：
  map.npz            實車建圖圈後的地圖（live_mapper 的 log-odds，迴環修正後重建）
  loop_closure.json  實車建圖圈關鍵幀的時間與迴環修正量（t, dx, dy, dyaw）
  slam_base.tum      實車的 VIO 位姿（odom 座標）
輸出（座標都已平移到以場地中心為原點，給 Gazebo 用）：
  obstacles  方塊清單（同 generate_world 的格式）
  route      建圖圈路線（實際軌跡加上迴環修正量後，簡化成折線）
  start      出發點 (x, y, yaw)
  free       實車看過的空地格中心（挑導航目標用）
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

CELL_M = 0.1          # 障礙方塊的格子（地圖 0.05 m 兩兩合併，方塊數少一點 Gazebo 才跑得動）
PATH_CLEAR_M = 0.22   # 實車開過的路線兩側這麼寬內不放障礙：車身掃過的範圍是空的，車身離 base_link 最遠 hypot(0.195, 0.08) = 0.21 m（0.15 時建圖路線轉彎處車角會擦到，realsim3/4）
OBSTACLE_HEIGHT_M = 0.8   # 地圖沒有高度資訊，統一用 0.8 m（深度建圖只看 0.08–1.0 m 的障礙）


def lap_trajectory(loop: dict, slam_base_tum: Path, step_m: float = 0.05) -> np.ndarray:
    """建圖圈的實際軌跡 (x, y, yaw)，map 座標：slam_base.tum（odom 座標）取關鍵幀的時間範圍、轉到 map，
    加上 loop_closure.json 每個關鍵幀的修正量 (t, dx, dy, dyaw)（依時間內插），再每 step_m 取一點。"""
    tum = np.loadtxt(slam_base_tum)
    q_all = tum[:, 4:8]
    yaw_all = np.arctan2(2 * (q_all[:, 3] * q_all[:, 2] + q_all[:, 0] * q_all[:, 1]), 1 - 2 * (q_all[:, 1] ** 2 + q_all[:, 2] ** 2))
    # map → odom 的初值：slam_tf_bridge 把第一筆位姿當成出發點（map 原點、朝向 0）。full093 第一筆朝向 −90°，
    # 建圖圈結束的錨點 (−0.278, −0.19, 89.96°) = 這個初值 + 迴環修正 (−0.35, −0.19)，對得上
    a0 = -yaw_all[0]
    rot = np.array([[math.cos(a0), -math.sin(a0)], [math.sin(a0), math.cos(a0)]])
    off = -rot @ tum[0, 1:3]
    kf = np.array(loop["keyframes"], float)
    m = (tum[:, 0] >= kf[0, 0]) & (tum[:, 0] <= kf[-1, 0])
    t = tum[m, 0]
    xy = tum[m, 1:3] @ rot.T + off
    yaw = yaw_all[m] + a0
    xy = xy + np.stack([np.interp(t, kf[:, 0], kf[:, 1]), np.interp(t, kf[:, 0], kf[:, 2])], axis=1)
    yaw = yaw + np.interp(t, kf[:, 0], kf[:, 3])
    keep, last = [0], xy[0]
    for i in range(1, len(xy)):
        if np.hypot(*(xy[i] - last)) >= step_m:
            keep.append(i)
            last = xy[i]
    return np.column_stack([xy[keep], yaw[keep]])


def simplify(points: np.ndarray, tol: float) -> list[int]:
    """Douglas–Peucker：保留的點索引。"""
    keep = {0, len(points) - 1}
    stack = [(0, len(points) - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        p, q = points[a], points[b]
        d = q - p
        n = np.hypot(*d)
        seg = points[a + 1:b]
        dist = np.abs(d[0] * (seg[:, 1] - p[1]) - d[1] * (seg[:, 0] - p[0])) / n if n > 1e-9 else np.hypot(*(seg - p).T)
        i = int(np.argmax(dist))
        if dist[i] > tol:
            keep.add(a + 1 + i)
            stack += [(a, a + 1 + i), (a + 1 + i, b)]
    return sorted(keep)


def rectangles(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """二值格子 → 不重疊的長方形 (row0, col0, rows, cols)：每列找連續段，和上一列同位置同寬的段往下延伸。"""
    rects, open_runs = [], {}
    for r in range(mask.shape[0] + 1):
        runs = {}
        if r < mask.shape[0]:
            row = np.r_[False, mask[r], False].astype(np.int8)
            d = np.diff(row)
            for c0, c1 in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
                runs[(c0, c1)] = r
        nxt = {}
        for key, r0 in open_runs.items():
            if key in runs:
                nxt[key] = r0
            else:
                rects.append((r0, key[0], r - r0, key[1] - key[0]))
        for key, r0 in runs.items():
            nxt.setdefault(key, r0)
        open_runs = nxt
    return rects


def load_real_layout(map_npz: Path, loop_json: Path, slam_base_tum: Path, route_tol: float = 0.05) -> dict:
    z = np.load(map_npz)
    lo, res, org = z["logodds"], float(z["resolution"]), np.asarray(z["origin_xy"], float)
    occ, free = lo > 0.5, lo < -0.5
    loop = json.loads(Path(loop_json).read_text(encoding="utf-8"))
    kf = lap_trajectory(loop, slam_base_tum)

    # 0.05 m → CELL_M：任一格是障礙就算障礙
    f = int(round(CELL_M / res))
    h, w = (occ.shape[0] // f) * f, (occ.shape[1] // f) * f
    coarse = occ[:h, :w].reshape(h // f, f, w // f, f).any(axis=(1, 3))
    cy, cx = np.mgrid[0:coarse.shape[0], 0:coarse.shape[1]]
    xs, ys = org[0] + (cx + 0.5) * CELL_M, org[1] + (cy + 0.5) * CELL_M
    # 實車開過的路線附近清掉（路線點每 0.05 m 補一點）
    dense = kf[:, :2]   # lap_trajectory 已經每 0.05 m 一點
    near = np.zeros_like(coarse)
    for p in dense:
        near |= np.hypot(xs - p[0], ys - p[1]) < PATH_CLEAR_M + CELL_M / 2
    cleared = int((coarse & near).sum())
    coarse &= ~near

    # 場地中心（看過的格子的外框中心）→ 模擬原點
    ky, kx = np.nonzero(occ | free)
    lo_xy = org + np.array([kx.min(), ky.min()]) * res
    hi_xy = org + np.array([kx.max() + 1, ky.max() + 1]) * res
    center = (lo_xy + hi_xy) / 2

    obstacles = []
    for r0, c0, nr, nc in rectangles(coarse):
        x = org[0] + (c0 + nc / 2) * CELL_M - center[0]
        y = org[1] + (r0 + nr / 2) * CELL_M - center[1]
        obstacles.append({"name": f"real_{len(obstacles):03d}", "x": round(float(x), 3), "y": round(float(y), 3),
                          "sx": round(nc * CELL_M, 3), "sy": round(nr * CELL_M, 3), "height": OBSTACLE_HEIGHT_M})

    pts = kf[:, :2] - center
    idx = simplify(pts, route_tol)
    route = [[round(float(x), 3), round(float(y), 3)] for x, y in pts[idx]]
    route[-1] = route[0]   # 建圖圈回到出發點（實車結束時離出發點 0.4 m 是 VIO 的漂移，迴環修正後是同一點）
    fy, fx = np.nonzero(free)
    free_xy = np.stack([org[0] + (fx + 0.5) * res - center[0], org[1] + (fy + 0.5) * res - center[1]], axis=1)
    return {
        "center": [float(center[0]), float(center[1])],
        "half_extent": [float((hi_xy - lo_xy)[0] / 2), float((hi_xy - lo_xy)[1] / 2)],
        "obstacles": obstacles,
        "route": route,
        "start": [float(pts[0, 0]), float(pts[0, 1]), float(kf[0, 2])],
        "free": free_xy,
        "lap_length_m": float(loop["traveled"]),
        "lap_duration_s": float(loop["keyframes"][-1][0] - loop["keyframes"][0][0]),
        "cleared_cells": cleared,
    }
