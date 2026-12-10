"""建圖圈後的探索：開到房間內部幾個視點、原地轉一圈，把建圖圈沒看到的格子補起來（更新紀錄 046）。

建圖圈只繞外圈，房間內部的障礙物常只有朝外的一面在地圖上（demo046_gap_s33：車子旁邊的障礙物大多是 unknown）。
導航時規劃會穿過這些 unknown（ALLOW_UNKNOWN=1），只靠即時深度避障，相機只朝前，車身側面和後面是死角；
掃描比對也只能對到一個面而給出錯的修正。

只用自己的地圖（/map），不用真值：
  1. 候選視點：可以從車子目前位置經 free 格到達（離 occupied 至少 reach_clear_m），而且離 occupied 和 unknown
     都至少 spin_clear_m（原地轉時車角的半徑約 0.27 m，unknown 裡可能有障礙物）。
  2. 視點的分數：轉一圈看得到的 unknown 格數（每 5° 一條射線，遇到 occupied 停；穿過 unknown 時最多算 unknown_cap_m，
     再遠看不到），減去距離的成本。已經去過的視點附近不再選。
  3. 用 Nav2 開過去，原地轉一圈（自己送角速度，見 rotate_in_place），重新看地圖選下一個；最好的分數低於 min_gain 格、
     去了 max_views 個視點或超過時間就結束。

live_mapper 在 FREEZE_MAP=2 時只鎖建圖圈看過的格子，unknown 的格子導航中照常補，所以探索看到的會進地圖。
探索完 run_nav_sim.sh 再呼叫一次 freeze / localize，把補起來的格子也鎖住、當成掃描比對的參考。

實車（run_real.sh EXPLORE=1，更新紀錄 102）：--wall-time 用系統時間；原地轉改成看 TF 累加的朝向轉滿一圈才停
（實車實際轉速是指令的 1.46–1.8 倍，096，照時間算會轉超過一圈）；結束時 allow_unknown 改回探索前的值（097 起實車是 false）。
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


def lap_region_mask(shape, origin_xy, res: float, path_xy, near_m: float) -> np.ndarray:
    """建圖路線圍起來的範圍（路線當多邊形、填滿）或離路線 near_m 內的格子（116）。path_xy 少於 3 點時只用「離路線」。"""
    import cv2
    h, w = shape
    pts = np.round((np.asarray(path_xy, float) - np.asarray(origin_xy, float)) / res - 0.5).astype(np.int32)  # (x→j, y→i)
    line = np.zeros((h, w), np.uint8)
    cv2.polylines(line, [pts.reshape(-1, 1, 2)], len(pts) >= 3, 1)   # 頭尾相連（建圖圈回到出發點）
    near = distance_transform_edt(line == 0) * res <= near_m
    # 圍起來的範圍：從地圖外框 flood fill 到不了的格子。不用 fillPoly：繞兩圈的路線重疊，奇偶規則會把圈內挖空
    outside = np.pad(line, 1).copy()
    ff_mask = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(outside, ff_mask, (0, 0), 2)
    inside = outside[1:-1, 1:-1] == 0
    return inside | near


def choose_viewpoint(grid: np.ndarray, origin_xy, res: float, robot_xy, visited: list, *, spin_clear_m: float = 0.35,
                     reach_clear_m: float = 0.25, range_m: float = 2.5, unknown_cap_m: float = 0.6,
                     stride: int = 4, dist_cost: float = 10.0, visited_radius_m: float = 0.6, region=None):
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
    if region is not None:
        cand &= region   # 116：只選建圖路線圍起來的範圍或路線附近（rs12_flowA1 開到路線外 2 m 多的空地，定位漂、之後卡住）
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


def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


class TurnCounter:
    """累加朝向變化（每次取最短的角度差），用來判斷原地轉滿一圈。"""

    def __init__(self):
        self.last, self.total = None, 0.0

    def update(self, yaw: float) -> float:
        if self.last is not None:
            self.total += wrap(yaw - self.last)
        self.last = yaw
        return self.total


def lethal_within(costmap, radius_m: float) -> bool:
    """rolling window local costmap（車子在中心）上 radius_m 內有沒有致命格（100）。"""
    g = np.array(costmap.data, np.int16).reshape(costmap.info.height, costmap.info.width)
    ii, jj = np.nonzero(g == 100)
    if len(ii) == 0:
        return False
    d = np.hypot(ii - (g.shape[0] - 1) / 2, jj - (g.shape[1] - 1) / 2) * costmap.info.resolution
    return bool(d.min() < radius_m)


def main() -> int:
    import rclpy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import OccupancyGrid
    from rclpy.duration import Duration
    from rclpy.parameter import Parameter
    from rclpy.parameter_client import AsyncParameterClient
    from std_srvs.srv import SetBool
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
    parser.add_argument("--spin-rate", type=float, default=0.4, help="原地轉的角速度（rad/s，同 045 建圖圈角落轉圈）")
    parser.add_argument("--spin-clear", type=float, default=0.32, help="local costmap 這個半徑內有致命格就不轉（車角半徑約 0.27 m）")
    parser.add_argument("--wall-time", action="store_true", help="實車：用系統時間（沒有 /clock）")
    parser.add_argument("--view-clear", type=float, default=0.5,
                        help="視點離地圖上 occupied / unknown 至少這麼遠（m）。103：0.35 時 explore102b 第 4 個視點離真實障礙物面只有 0.30 m，"
                             "車角半徑 0.264 m，VIO 尺度塌縮多衝 0.1 m 後原地轉就擦到；模擬與實車都用 0.5")
    parser.add_argument("--path-near", type=float, default=1.0,
                        help="視點要在建圖路線（/reloc/lap_path）圍起來的範圍內或離路線這麼近（m）；0 不限制（116）")
    args = parser.parse_args()
    rclpy.init()
    node = GoalRunner(sim_time=not args.wall_time)
    node.get_logger().info("探索開始")
    # 原地轉不用 Nav2 Spin：b40_s33、b41_s33 視點上離最近真實障礙物 0.47–0.68 m、local costmap 0.7 m 內也沒有致命格，
    # Spin 仍轉到一半就「Collision Ahead」中止（7 次全部）。改成自己送角速度到控制器的輸出話題，照樣經過 collision monitor
    cmd_pub = node.create_publisher(Twist, "/cmd_vel_nav", 10)
    tf_buffer = Buffer(cache_time=Duration(seconds=10.0))
    TransformListener(tf_buffer, node)
    state = {}
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
    node.create_subscription(OccupancyGrid, "/map", lambda m: state.__setitem__("map", m), latched)
    node.create_subscription(OccupancyGrid, "/local_costmap/costmap", lambda m: state.__setitem__("local", m), latched)
    from nav_msgs.msg import Path as PathMsg
    node.create_subscription(PathMsg, "/reloc/lap_path",
                             lambda m: state.__setitem__("lap_path", [(p.pose.position.x, p.pose.position.y) for p in m.poses]), latched)
    if not node.client.wait_for_server(timeout_sec=60.0):
        print("等不到 navigate_to_pose 動作伺服器")
        return 2
    # 探索時規劃不穿過 unknown：視點都在 unknown 旁邊，最短路線常穿過 unknown，裡面有沒畫的障礙物，RPP 一直「collision ahead」
    # 到 patience 用完（b41_s11 6 個視點 5 個中止）；走在地圖已知的地方，定位也比較好（b41_s33 往內部開時 30 s 漂 0.31 m 擦到障礙物）
    planner_params = AsyncParameterClient(node, "planner_server")
    freeze = node.create_client(SetBool, "/live_mapper/freeze")

    def get_allow_unknown():
        if planner_params.wait_for_services(timeout_sec=5.0):
            fut = planner_params.get_parameters(["GridBased.allow_unknown"])
            rclpy.spin_until_future_complete(node, fut, timeout_sec=5.0)
            if fut.result() is not None and fut.result().values:
                return bool(fut.result().values[0].bool_value)
        return None

    def set_allow_unknown(value: bool) -> None:
        if planner_params.wait_for_services(timeout_sec=5.0):
            fut = planner_params.set_parameters([Parameter("GridBased.allow_unknown", value=value)])
            rclpy.spin_until_future_complete(node, fut, timeout_sec=5.0)
            node.get_logger().info(f"規劃 allow_unknown = {value}")

    def relock() -> None:
        """把剛轉一圈補起來的格子鎖住，也更新掃描比對的參考（live_mapper 的 freeze 服務）。"""
        if freeze.wait_for_service(timeout_sec=5.0):
            fut = freeze.call_async(SetBool.Request(data=True))
            rclpy.spin_until_future_complete(node, fut, timeout_sec=10.0)

    allow_unknown_before = get_allow_unknown()
    set_allow_unknown(False)
    deadline = time.monotonic() + 30.0
    while (node.now_s() <= 0.0 or "map" not in state) and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)

    def robot_pose():
        for _ in range(50):
            try:
                tf = tf_buffer.lookup_transform("map", "base_link", Time()).transform
                q = tf.rotation
                return tf.translation.x, tf.translation.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            except TransformException:
                rclpy.spin_once(node, timeout_sec=0.1)
        return None

    def robot_xy():
        p = robot_pose()
        return None if p is None else p[:2]

    def rotate_in_place() -> str:
        """原地轉一圈：轉之前和轉的時候 local costmap 在 spin_clear 內有致命格、或 VIO 失效就停。"""
        for _ in range(10):
            rclpy.spin_once(node, timeout_sec=0.05)
        if "local" in state and lethal_within(state["local"], args.spin_clear):
            return "too_close"
        cmd = Twist()
        # 看 TF 累加的朝向轉滿一圈才停（102）；查不到 TF 或轉不動時，照指令的兩倍時間結束
        t0, wall_end = node.now_s(), time.monotonic() + 60.0 + 4 * math.pi / args.spin_rate   # 模擬時間停住時也會結束
        turns = TurnCounter()
        p = robot_pose()
        if p is not None:
            turns.update(p[2])
        result = "succeeded"
        while node.now_s() - t0 < 4 * math.pi / args.spin_rate and time.monotonic() < wall_end:
            rclpy.spin_once(node, timeout_sec=0.05)
            try:
                q = tf_buffer.lookup_transform("map", "base_link", Time()).transform.rotation
                if abs(turns.update(math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))) >= 2 * math.pi:
                    break
            except TransformException:
                pass
            if node.guard_state != "ok":
                result = "vio_failed"; break
            if "local" in state and lethal_within(state["local"], args.spin_clear - 0.02):
                result = "obstacle"; break
            cmd.angular.z = args.spin_rate
            cmd_pub.publish(cmd)
        else:
            if result == "succeeded":
                result = "time_limit"   # 指令兩倍時間還沒轉滿一圈
        cmd.angular.z = 0.0
        for _ in range(3):
            cmd_pub.publish(cmd)
        node.get_logger().info(f"原地轉 {math.degrees(turns.total):.0f}°，{node.now_s() - t0:.1f} s：{result}")
        return result

    def unknown_count(m) -> int:
        return int(sum(1 for v in m.data if v == UNKNOWN))

    start = node.now_s()
    visited, log = [], []
    failed_in_row = 0
    before = unknown_count(state["map"])
    wall_end = time.monotonic() + 3 * args.budget_s   # 模擬比即時慢或停住時的上限
    while len(visited) < args.max_views and node.now_s() - start < args.budget_s and time.monotonic() < wall_end:
        node.wait_until_healthy()
        for _ in range(10):   # 拿最新的地圖
            rclpy.spin_once(node, timeout_sec=0.05)
        m, xy = state["map"], robot_xy()
        if xy is None:
            node.get_logger().warn("查不到車子位置，結束探索")
            break
        grid = np.array(m.data, np.int8).reshape(m.info.height, m.info.width)
        origin = (m.info.origin.position.x, m.info.origin.position.y)
        region = None
        if args.path_near > 0 and len(state.get("lap_path", [])) >= 2:
            region = lap_region_mask(grid.shape, origin, m.info.resolution, state["lap_path"], args.path_near)
        elif args.path_near > 0 and not visited:
            node.get_logger().warn("沒有收到建圖路線 /reloc/lap_path：視點不限範圍")
        view = choose_viewpoint(grid, origin, m.info.resolution, xy, visited, spin_clear_m=args.view_clear, region=region)
        if view is None or view[2] < args.min_gain:
            node.get_logger().info(f"沒有值得去的視點（最好 {None if view is None else view[2]} 格），結束探索")
            break
        x, y, gain = view
        visited.append((x, y))
        node.get_logger().info(f"探索視點 {len(visited)}：({x:.2f}, {y:.2f})，預計看到 unknown {gain} 格")
        node.recovered_during_goal = False
        r = node.go(x, y, args.timeout)
        if r["status"] != "succeeded" and node.recovered_during_goal:
            # 導航中 VIO 失效（b40_s33 第 1 個視點遇到強制失效就放棄了）：等恢復後重送一次
            node.get_logger().warn("視點導航在 VIO 恢復期間失敗，等恢復後重送")
            node.wait_until_healthy()
            r = node.go(x, y, args.timeout)
        entry = {"view": [x, y], "gain": gain, "nav": r["status"]}
        if r["status"] == "succeeded":
            entry["spin"] = rotate_in_place()
            if entry["spin"] in ("succeeded", "time_limit"):
                relock()
        node.get_logger().info(f"  → 導航 {entry['nav']}、原地轉 {entry.get('spin', '-')}")
        log.append(entry)
        # 連續 2 個視點開不到就結束：車子多半停在窄處，再試只會越卡越深（b46_s42 最後 4 個視點都中止，
        # 之後前 2 個目標 19 s 就規劃不出來，更新紀錄 048）
        failed_in_row = 0 if r["status"] == "succeeded" else failed_in_row + 1
        if failed_in_row >= 2:
            node.get_logger().warn("連續 2 個視點開不到，結束探索")
            break
    for _ in range(30):   # 等最後一圈整合進地圖
        rclpy.spin_once(node, timeout_sec=0.1)
    set_allow_unknown(True if allow_unknown_before is None else allow_unknown_before)   # 改回探索前的值（102）
    after = unknown_count(state["map"])
    summary = {"views": log, "unknown_before": before, "unknown_after": after, "duration_s": node.now_s() - start}
    args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"探索結束：{len(log)} 個視點，unknown {before} → {after} 格，{summary['duration_s']:.0f} s")
    node.destroy_node()
    rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
