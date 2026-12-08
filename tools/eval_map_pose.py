#!/usr/bin/env python3
"""模擬：用 bag 的 /reloc/anchor（odom 原點在 map 的位姿）× slam_base.tum（odom 座標）得到 map 位姿，和 truth.tum 比（模擬的 map = 世界座標）。
只算第一個錨點之後的時間；用法：pixi run python tools/eval_map_pose.py outputs/nav/<run>（更新紀錄 099）"""
from __future__ import annotations

import sys

import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, "tools")
from bag_utils import read_messages, stamp_s  # noqa: E402


def pose_matrix(pos, quat) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = R.from_quat(quat).as_matrix()
    m[:3, 3] = pos
    return m


def main() -> int:
    run = sys.argv[1].rstrip("/")
    anchors = []
    for _, msg in read_messages(run + "/bag", ["/reloc/anchor"]):
        p, q = msg.pose.position, msg.pose.orientation
        anchors.append((stamp_s(msg), pose_matrix([p.x, p.y, p.z], [q.x, q.y, q.z, q.w])))
    if not anchors:
        print("沒有錨點")
        return 1
    ts = np.array([a for a, _ in anchors])
    for a, m in anchors:
        print(f"錨點 t={a:.2f}：({m[0, 3]:.3f}, {m[1, 3]:.3f}, {np.degrees(np.arctan2(m[1, 0], m[0, 0])):.1f}°)")
    est, truth = np.loadtxt(run + "/slam_base.tum"), np.loadtxt(run + "/truth.tum")
    rows = []
    for r in est:
        k = np.searchsorted(ts, r[0]) - 1
        if k < 0:
            continue
        p = anchors[k][1] @ pose_matrix(r[1:4], r[4:8])
        tx, ty = np.interp(r[0], truth[:, 0], truth[:, 1]), np.interp(r[0], truth[:, 0], truth[:, 2])
        yt = R.from_quat(truth[min(np.searchsorted(truth[:, 0], r[0]), len(truth) - 1), 4:8]).as_euler("zyx")[0]
        dyaw = np.degrees(np.angle(np.exp(1j * (np.arctan2(p[1, 0], p[0, 0]) - yt))))
        rows.append((r[0] - ts[0], np.hypot(p[0, 3] - tx, p[1, 3] - ty), abs(dyaw)))
    o = np.array(rows)
    for lo, hi in [(0, 3), (3, 30), (30, 60), (60, 120), (120, 1e9)]:
        m = (o[:, 0] >= lo) & (o[:, 0] < hi)
        if m.any():
            print(f"錨點後 {lo}–{'結束' if hi > 1e8 else hi} s：{m.sum()} 筆，位置 平均 {o[m, 1].mean():.3f} / 最大 {o[m, 1].max():.3f} m，"
                  f"朝向 平均 {o[m, 2].mean():.2f} / 最大 {o[m, 2].max():.2f}°")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
