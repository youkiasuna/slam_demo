"""建圖圈後的探索：開到房間內部幾個視點、原地轉一圈，把建圖圈沒看到的格子補起來（更新紀錄 046）。

建圖圈只繞外圈，房間內部的障礙物常只有朝外的一面在地圖上（demo046_gap_s33：車子旁邊的障礙物大多是 unknown）。
導航時規劃會穿過這些 unknown（ALLOW_UNKNOWN=1），只靠即時深度避障，相機只朝前，車身側面和後面是死角；
掃描比對也只能對到一個面而給出錯的修正。

只用自己的地圖（/map），不用真值：
  1. 候選視點：可以從車子目前位置經 free 格到達（離 occupied 至少 reach_clear_m），而且離 occupied 和 unknown
     都至少 spin_clear_m（原地轉時車角的半徑約 0.27 m，unknown 裡可能有障礙物）。
  2. 視點的分數：轉一圈看得到的 unknown 格數（每 5° 一條射線，遇到 occupied 停；穿過 unknown 時最多算 unknown_cap_m，
     再遠看不到），減去距離的成本。已經去過的視點附近不再選。
  3. 用 Nav2 開過去，原地轉一圈（Nav2 Spin，有碰撞檢查），重新看地圖選下一個；最好的分數低於 min_gain 格、
     去了 max_views 個視點或超過時間就結束。

live_mapper 在 FREEZE_MAP=2 時只鎖建圖圈看過的格子，unknown 的格子導航中照常補，所以探索看到的會進地圖。
探索完 run_nav_sim.sh 再呼叫一次 freeze / localize，把補起來的格子也鎖住、當成掃描比對的參考。
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, label

UNKNOWN, FREE, OCCUPIED = -1, 0, 100


def visible_unknown(grid: np.ndarray, cell: tuple[int, int], res: float, range_m: float, unknown_cap_m: float,
                    n_rays: int = 72) -> int:
    """從 cell 轉一圈看得到的 unknown 格數。射線遇到 occupied 停；穿過 unknown 超過 unknown_cap_m 也停。"""
    h, w = grid.shape
    steps = np.arange(1, int(range_m / res) + 1)
    a = np.arange(n_rays) * 2 * math.pi / n_rays
    ii = np.round(cell[0] + np.sin(a)[:, None] * steps[None, :]).astype(np.int64)
    jj = np.round(cell[1] + np.cos(a)[:, None] * steps[None, :]).astype(np.int64)
    inside = (ii >= 0) & (ii < h) & (jj >= 0) & (jj < w)
    v = np.full(ii.shape, OCCUPIED, np.int16)
    v[inside] = grid[ii[inside], jj[inside]]
    blocked = np.cumsum(v == OCCUPIED, axis=1) > 0
    unk = (v == UNKNOWN) & ~blocked
    unk &= np.cumsum(unk, axis=1) <= int(unknown_cap_m / res)
    return len(set(zip(ii[unk].tolist(), jj[unk].tolist())))


def choose_viewpoint(grid: np.ndarray, origin_xy, res: float, robot_xy, visited: list, *, spin_clear_m: float = 0.35,
                     reach_clear_m: float = 0.25, range_m: float = 2.5, unknown_cap_m: float = 0.6,
                     stride: int = 4, dist_cost: float = 10.0, visited_radius_m: float = 0.6):
    """回傳 (x, y, gain) 或 None。gain 是看得到的 unknown 格數；選 gain − dist_cost·距離 最大的。"""
    occ, unk = grid == OCCUPIED, grid == UNKNOWN
    d_occ = distance_transform_edt(~occ) * res
    d_blocked = distance_transform_edt(~(occ | unk)) * res
    passable = (grid == FREE) & (d_occ >= reach_clear_m)
    comp, _ = label(passable)
    ri = int((robot_xy[1] - origin_xy[1]) / res)
    rj = int((robot_xy[0] - origin_xy[0]) / res)
    pi, pj = np.nonzero(passable)
    if len(pi) == 0:
        return None
    k = int(np.argmin((pi - ri) ** 2 + (pj - rj) ** 2))   # 車子所在格不一定 passable（離障礙物近），取最近的
    reach = comp == comp[pi[k], pj[k]]
    cand = reach & (d_blocked >= spin_clear_m)
    mask = np.zeros_like(cand)
    mask[::stride, ::stride] = True
    ci, cj = np.nonzero(cand & mask)
    best = None
    for i, j in zip(ci.tolist(), cj.tolist()):
        x, y = origin_xy[0] + (j + 0.5) * res, origin_xy[1] + (i + 0.5) * res
        if any(math.hypot(x - vx, y - vy) < visited_radius_m for vx, vy in visited):
            continue
        gain = visible_unknown(grid, (i, j), res, range_m, unknown_cap_m)
        score = gain - dist_cost * math.hypot(x - robot_xy[0], y - robot_xy[1])
        if best is None or score > best[0]:
            best = (score, x, y, gain)
    return None if best is None else best[1:]


def main() -> int:
    import rclpy
    from nav2_msgs.action import Spin
    from nav_msgs.msg import OccupancyGrid
    from rclpy.action import ActionClient
    from rclpy.duration import Duration
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from rclpy.time import Time
    from tf2_ros import Buffer, TransformException, TransformListener

    from run_goals import GoalRunner

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-views", type=int, default=6)
    parser.add_argument("--budget-s", type=float, default=300.0, help="探索的模擬時間上限")
    parser.add_argument("--min-gain", type=int, default=40, help="看得到的 unknown 少於這麼多格就結束")
    parser.add_argument("--timeout", type=float, default=90.0, help="每個視點的導航上限（模擬秒）")
    args = parser.parse_args()
    rclpy.init()
    node = GoalRunner()
    node.get_logger().info("探索開始")
    spin = ActionClient(node, Spin, "spin")
    tf_buffer = Buffer(cache_time=Duration(seconds=10.0))
    TransformListener(tf_buffer, node)
    state = {}
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
    node.create_subscription(OccupancyGrid, "/map", lambda m: state.__setitem__("map", m), latched)
    if not node.client.wait_for_server(timeout_sec=60.0) or not spin.wait_for_server(timeout_sec=30.0):
        print("等不到 navigate_to_pose / spin 動作伺服器")
        return 2
    deadline = time.monotonic() + 30.0
    while (node.now_s() <= 0.0 or "map" not in state) and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)

    def robot_xy():
        for _ in range(50):
            try:
                t = tf_buffer.lookup_transform("map", "base_link", Time()).transform.translation
                return t.x, t.y
            except TransformException:
                rclpy.spin_once(node, timeout_sec=0.1)
        return None

    def unknown_count(m) -> int:
        return int(sum(1 for v in m.data if v == UNKNOWN))

    start = node.now_s()
    visited, log = [], []
    before = unknown_count(state["map"])
    while len(visited) < args.max_views and node.now_s() - start < args.budget_s:
        node.wait_until_healthy()
        for _ in range(10):   # 拿最新的地圖
            rclpy.spin_once(node, timeout_sec=0.05)
        m, xy = state["map"], robot_xy()
        if xy is None:
            node.get_logger().warn("查不到車子位置，結束探索")
            break
        grid = np.array(m.data, np.int8).reshape(m.info.height, m.info.width)
        origin = (m.info.origin.position.x, m.info.origin.position.y)
        view = choose_viewpoint(grid, origin, m.info.resolution, xy, visited)
        if view is None or view[2] < args.min_gain:
            node.get_logger().info(f"沒有值得去的視點（最好 {None if view is None else view[2]} 格），結束探索")
            break
        x, y, gain = view
        visited.append((x, y))
        node.get_logger().info(f"探索視點 {len(visited)}：({x:.2f}, {y:.2f})，預計看到 unknown {gain} 格")
        r = node.go(x, y, args.timeout)
        entry = {"view": [x, y], "gain": gain, "nav": r["status"]}
        if r["status"] == "succeeded":
            goal = Spin.Goal()
            goal.target_yaw = 2 * math.pi
            goal.time_allowance = Duration(seconds=40.0).to_msg()
            send = spin.send_goal_async(goal)
            rclpy.spin_until_future_complete(node, send, timeout_sec=10.0)
            handle = send.result()
            if handle is not None and handle.accepted:
                res = handle.get_result_async()
                rclpy.spin_until_future_complete(node, res, timeout_sec=120.0)
                entry["spin"] = "succeeded" if res.done() and res.result().status == 4 else "failed"
            else:
                entry["spin"] = "rejected"
        node.get_logger().info(f"  → 導航 {entry['nav']}、原地轉 {entry.get('spin', '-')}")
        log.append(entry)
    for _ in range(30):   # 等最後一圈整合進地圖
        rclpy.spin_once(node, timeout_sec=0.1)
    after = unknown_count(state["map"])
    summary = {"views": log, "unknown_before": before, "unknown_after": after, "duration_s": node.now_s() - start}
    args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"探索結束：{len(log)} 個視點，unknown {before} → {after} 格，{summary['duration_s']:.0f} s")
    node.destroy_node()
    rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
