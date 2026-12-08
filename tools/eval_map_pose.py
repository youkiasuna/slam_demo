#!/usr/bin/env python3
"""模擬：重建 slam_tf_bridge 的 map → odom（/reloc/anchor 直接設定、/reloc/correction 依 smoothing 部分套用），
× slam_base.tum（odom 座標）得到 map 位姿，和 truth.tum 比（模擬的 map = 世界座標）。
只算第一個錨點之後的時間（更新紀錄 099；103 補上 /reloc/correction，之前只用錨點會高估導航中的誤差）。
用法：pixi run python tools/eval_map_pose.py outputs/nav/<run> [起 迄 間隔]（給時間範圍時另印逐點的位姿比較，模擬時間 s）"""
from __future__ import annotations

import sys

import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, "tools")
sys.path.insert(0, "nav")
from bag_utils import read_messages, stamp_s  # noqa: E402
from slam_tf_bridge import blend_correction, quat_to_matrix, rot_z, se3, yaw_of  # noqa: E402

SMOOTHING = 0.5   # slam_tf_bridge correction_smoothing 預設


def pose_matrix(pos, quat) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = R.from_quat(quat).as_matrix()
    m[:3, 3] = pos
    return m


def map_odom_events(bag: str) -> list[tuple[float, str, np.ndarray]]:
    """bag 裡的錨點與修正，依時間排序：(t, "anchor" | "correction", 4 自由度矩陣)。"""
    events = []
    for topic, msg in read_messages(bag, ["/reloc/anchor", "/reloc/correction"]):
        p, q = msg.pose.position, msg.pose.orientation
        rot = quat_to_matrix(q)
        m = se3(rot_z(yaw_of(rot)), (p.x, p.y, 0.0)) if topic == "/reloc/anchor" else se3(rot, (p.x, p.y, 0.0))
        events.append((stamp_s(msg), "anchor" if topic == "/reloc/anchor" else "correction", m))
    return sorted(events, key=lambda e: e[0])


def main() -> int:
    run = sys.argv[1].rstrip("/")
    events = map_odom_events(run + "/bag")
    anchors = [(t, m) for t, kind, m in events if kind == "anchor"]
    if not anchors:
        print("沒有錨點")
        return 1
    for a, m in anchors:
        print(f"錨點 t={a:.2f}：({m[0, 3]:.3f}, {m[1, 3]:.3f}, {np.degrees(np.arctan2(m[1, 0], m[0, 0])):.1f}°)")
    print(f"修正 {sum(k == 'correction' for _, k, _ in events)} 次（smoothing {SMOOTHING}）")
    series = [float(v) for v in sys.argv[2:5]] if len(sys.argv) >= 5 else None
    est, truth = np.loadtxt(run + "/slam_base.tum"), np.loadtxt(run + "/truth.tum")
    rows, t_map_odom, k, next_print = [], None, 0, series[0] if series else None
    for r in est:
        while k < len(events) and events[k][0] <= r[0]:
            _, kind, m = events[k]
            if kind == "anchor":
                t_map_odom = m
            elif t_map_odom is not None:
                t_map_odom = blend_correction(m, SMOOTHING, t_map_odom)
            k += 1
        if t_map_odom is None:
            continue
        p = t_map_odom @ pose_matrix(r[1:4], r[4:8])
        tx, ty = np.interp(r[0], truth[:, 0], truth[:, 1]), np.interp(r[0], truth[:, 0], truth[:, 2])
        yt = R.from_quat(truth[min(np.searchsorted(truth[:, 0], r[0]), len(truth) - 1), 4:8]).as_euler("zyx")[0]
        ye = np.arctan2(p[1, 0], p[0, 0])
        dyaw = np.degrees(np.angle(np.exp(1j * (ye - yt))))
        rows.append((r[0] - anchors[0][0], np.hypot(p[0, 3] - tx, p[1, 3] - ty), abs(dyaw)))
        if series and series[0] <= r[0] <= series[1] and r[0] >= next_print:
            print(f"  t {r[0]:6.1f}  估計 ({p[0, 3]:5.2f}, {p[1, 3]:5.2f}, {np.degrees(ye):5.0f}°)  "
                  f"真值 ({tx:5.2f}, {ty:5.2f}, {np.degrees(yt):5.0f}°)  誤差 {rows[-1][1]:.2f} m")
            next_print = r[0] + series[2]
    o = np.array(rows)
    for lo, hi in [(0, 3), (3, 30), (30, 60), (60, 120), (120, 1e9)]:
        m = (o[:, 0] >= lo) & (o[:, 0] < hi)
        if m.any():
            print(f"錨點後 {lo}–{'結束' if hi > 1e8 else hi} s：{m.sum()} 筆，位置 平均 {o[m, 1].mean():.3f} / 最大 {o[m, 1].max():.3f} m，"
                  f"朝向 平均 {o[m, 2].mean():.2f} / 最大 {o[m, 2].max():.2f}°")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
