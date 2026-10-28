"""建圖圈關鍵幀的位姿圖優化（更新紀錄 050）。

迴環修正原本只用一個約束（建圖圈結束時對起點關鍵幀的量測），照走過的距離線性分攤漂移。漂移不是均勻累積時（轉彎、某一段 VIO 尺度偏），
中間的關鍵幀還是偏，房間內部的障礙物（建圖圈從遠處看到）就畫歪。這裡把所有能互相比對的關鍵幀都當約束一起優化：

  節點：建圖圈關鍵幀相機的平面位姿 (x, y, yaw)，起點關鍵幀固定（出發前存的，VIO 還沒漂）；最後一幀（迴環量測那張）也是節點。
  里程邊：相鄰節點之間 VIO 的相對位姿（權重隨距離下降，VIO 誤差隨距離累積）。
  迴環邊：沿路相隔夠遠、位置接近、朝向相近的關鍵幀對，i 的 ORB 特徵對 j 的 3D 點做 PnP，得到 i 相對 j 的位姿
  （j 自己的漂移不影響）；迴環量測（最後一幀對起點）也是一條。
  求解：scipy least_squares，Cauchy 損失（錯的比對影響有限）。

離線在 b48 / b48b 的 6 次建圖圈上（關鍵幀相機位置和真值比，中位 / 90%）：線性分攤 0.03–0.23 / 0.10–0.35 m，
位姿圖 0.03–0.20 / 0.05–0.37 m；3 次明顯變好（例如 0.18 / 0.23 → 0.03 / 0.05 m），沒有一次明顯變差。
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.optimize import least_squares


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def pose2(t: np.ndarray) -> np.ndarray:
    """4×4 → 平面位姿 (x, y, yaw)。"""
    return np.array([t[0, 3], t[1, 3], math.atan2(t[1, 0], t[0, 0])])


def rel2(a, b) -> np.ndarray:
    """b 在 a 座標系裡的平面位姿。"""
    c, s = math.cos(a[2]), math.sin(a[2])
    dx, dy = b[0] - a[0], b[1] - a[1]
    return np.array([c * dx + s * dy, -s * dx + c * dy, wrap(b[2] - a[2])])


def correction2(before, after) -> np.ndarray:
    """左乘到 map 座標、把 before 移到 after 的平面剛體變換 (tx, ty, yaw)：after = R(yaw)·before + t。"""
    yaw = wrap(after[2] - before[2])
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([after[0] - (c * before[0] - s * before[1]), after[1] - (s * before[0] + c * before[1]), yaw])


def pnp_relative(kp_i, desc_i, desc_j, pts_j, t_map_cam_j, intr, matcher, min_inliers: int = 30):
    """i 的特徵（像素 kp_i、描述子 desc_i）對 j 的 3D 點（map 座標）做 PnP，回傳 (i 相對 j 的平面位姿, 內點數) 或 None。"""
    ok = np.isfinite(pts_j).all(axis=1)
    if ok.sum() < min_inliers or desc_i is None or len(desc_i) < min_inliers:
        return None
    dj, pj = desc_j[ok], pts_j[ok]
    good = [a for a, b in (m for m in matcher.knnMatch(desc_i, dj, k=2) if len(m) == 2) if a.distance < 0.75 * b.distance]
    if len(good) < min_inliers:
        return None
    obj = np.array([pj[g.trainIdx] for g in good], np.float64)
    img = np.array([kp_i[g.queryIdx] for g in good], np.float64)
    found, rvec, tvec, inl = cv2.solvePnPRansac(obj, img, intr, None, reprojectionError=3.0, iterationsCount=200,
                                                confidence=0.99, flags=cv2.SOLVEPNP_EPNP)
    if not found or inl is None or len(inl) < min_inliers:
        return None
    r, _ = cv2.Rodrigues(rvec)
    t_cam_map = np.eye(4)
    t_cam_map[:3, :3], t_cam_map[:3, 3] = r, tvec[:, 0]
    return rel2(pose2(t_map_cam_j), pose2(np.linalg.inv(t_cam_map))), len(inl)


def optimize(poses0: np.ndarray, edges, fixed: int = 0) -> np.ndarray:
    """edges：(i, j, j 在 i 座標系的量測, 權重 (3,))。回傳優化後的平面位姿（fixed 節點不動）。"""
    free = [k for k in range(len(poses0)) if k != fixed]

    def unpack(x):
        p = poses0.copy()
        p[free] = x.reshape(-1, 3)
        return p

    def resid(x):
        p = unpack(x)
        out = np.empty(3 * len(edges))
        for k, (i, j, meas, w) in enumerate(edges):
            e = rel2(p[i], p[j]) - meas
            e[2] = wrap(e[2])
            out[3 * k:3 * k + 3] = e * w
        return out

    sol = least_squares(resid, poses0[free].ravel(), loss="cauchy", f_scale=1.0)
    return unpack(sol.x)


def lap_graph(keyframes, intr, last_pose, last_corrected, origin_index: int = 0, min_gap_m: float = 3.0,
              max_dist_m: float = 1.5, max_angle_deg: float = 45.0):
    """建圖圈的位姿圖：keyframes 有 t_map_cam、keypoints、descriptors、points_map、traveled。
    last_pose / last_corrected：迴環量測那一幀修正前後的平面位姿。回傳 (優化後的平面位姿（關鍵幀 + 最後一幀）, 迴環邊數)。"""
    poses0 = np.array([pose2(kf.t_map_cam) for kf in keyframes] + [last_pose])
    n = len(keyframes)
    edges = []
    for k in range(n):
        dist = max(float(np.hypot(*(poses0[k + 1, :2] - poses0[k, :2]))), 0.05)
        edges.append((k, k + 1, rel2(poses0[k], poses0[k + 1]), np.array([1.0, 1.0, 3.0]) / math.sqrt(dist / 0.3)))
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    n_loop = 0
    for i in range(n):
        for j in range(n):
            if abs(keyframes[i].traveled - keyframes[j].traveled) < min_gap_m:
                continue
            if (np.hypot(*(poses0[i, :2] - poses0[j, :2])) > max_dist_m
                    or abs(wrap(poses0[i, 2] - poses0[j, 2])) > math.radians(max_angle_deg)):
                continue
            r = pnp_relative(keyframes[i].keypoints, keyframes[i].descriptors, keyframes[j].descriptors,
                             keyframes[j].points_map, keyframes[j].t_map_cam, intr, matcher)
            if r is not None:
                edges.append((j, i, r[0], np.array([3.0, 3.0, 9.0])))
                n_loop += 1
    edges.append((origin_index, n, rel2(poses0[origin_index], last_corrected), np.array([3.0, 3.0, 9.0])))
    return optimize(poses0, edges, fixed=origin_index), n_loop


def interpolate_corrections(stamps: np.ndarray, corrections: np.ndarray, t: float) -> np.ndarray:
    """依時間戳在節點的修正量 (tx, ty, yaw) 之間線性內插；範圍外用最近的。"""
    yaw = np.unwrap(corrections[:, 2])
    return np.array([np.interp(t, stamps, corrections[:, 0]), np.interp(t, stamps, corrections[:, 1]),
                     wrap(float(np.interp(t, stamps, yaw)))])


def correction_matrix2(c) -> np.ndarray:
    """(tx, ty, yaw) → 4×4，左乘到 map 座標。"""
    m = np.eye(4)
    co, si = math.cos(c[2]), math.sin(c[2])
    m[:2, :2] = [[co, -si], [si, co]]
    m[:2, 3] = c[:2]
    return m
