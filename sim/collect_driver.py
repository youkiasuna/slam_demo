"""資料收集駕駛：沿 loop 走廊繞圈，產生給 SLAM 比較用的錄影。

用 Gazebo 真值位姿開車（只為了安全地走完固定路線），真值不會進入 SLAM 的輸入。
速度週期變化：地面車等速直線時 VIO 尺度不可觀，需要加減速激勵。

兩種行駛方式：
  stop_turn  每個轉角停車、原地轉（壓力測試：純旋轉對單目 SLAM 是退化情況）
  smooth     轉角走圓弧、不停車（導航時可讓控制器避免原地轉）

閉環的建圖圈（--cmd-topic /cmd_vel_safe）：指令經過 vio_guard；/vio_guard/state 不是 ok 時原地停住、
計時暫停，等 VIO 重新錨定後接著走（相當於操作者看到警告就停車等待，更新紀錄 017）。
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
import time
from pathlib import Path

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

MAX_LINEAR = 0.30
MIN_LINEAR = 0.10
MAX_ANGULAR = 0.8
SPEED_PERIOD_S = 8.0
LOOKAHEAD_M = 0.5
ARRIVE_M = 0.15
TURN_DONE_RAD = 0.05
CORNER_PAUSE_S = 1.0
STATIC_START_S = 5.0
STATIC_END_S = 3.0
# 建圖圈在角落原地轉一圈：關鍵幀只朝建圖圈前進的方向，反向開時比較常沒有一般修正（同向 94%、反向 86% 的時間 5 s 內有修正，
# 更新紀錄 044）；角落轉一圈補上沿牆往回看的關鍵幀與附近的地圖（更新紀錄 045）
CORNER_SPIN_RATE = 0.4


def wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_from_quaternion(q) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def world_to_frame(point, origin_xy_yaw):
    """世界座標 → 以 origin 為原點、origin 朝向為 x 軸的座標。"""
    ox, oy, oyaw = origin_xy_yaw
    dx, dy = point[0] - ox, point[1] - oy
    c, s = math.cos(oyaw), math.sin(oyaw)
    return (c * dx + s * dy, -s * dx + c * dy)


def lookahead_point(start, end, position, lookahead):
    """線段上位於 position 投影點前方 lookahead 的點。"""
    sx, sy = start
    ex, ey = end
    length = math.dist(start, end)
    if length < 1e-6:
        return end
    ux, uy = (ex - sx) / length, (ey - sy) / length
    along = (position[0] - sx) * ux + (position[1] - sy) * uy
    target = min(max(along, 0.0) + lookahead, length)
    return (sx + ux * target, sy + uy * target)


def speed_profile(t: float, low: float = MIN_LINEAR, high: float = MAX_LINEAR, period: float = SPEED_PERIOD_S) -> float:
    """正弦速度曲線。加速度振幅 = π·(high−low)/period，需明顯大於加速度計噪聲，尺度才可觀。"""
    mid = (high + low) / 2
    amp = (high - low) / 2
    return mid + amp * math.sin(2 * math.pi * t / period)


ARC_RADIUS_M = 0.6
ARC_SPEED = 0.15
PATH_STEP_M = 0.05


def warmup_route(loop_route, first: float = 1.5, second: float = 1.2) -> list[list[float]]:
    """迴環路線出發角附近的小三角形：沿第一段走 first 公尺 → 斜切到第二段（反方向的最後一段）second 公尺處 → 回到出發點。
    都在走廊或出發角內，轉彎時有平移，讓 VIO 先把加速度計 bias 估出來（更新紀錄 023）。"""
    start, nxt, last = (np.asarray(p, float) for p in (loop_route[0], loop_route[1], loop_route[-2]))
    u1 = (nxt - start) / np.linalg.norm(nxt - start)
    u2 = (last - start) / np.linalg.norm(last - start)
    a, b = start + first * u1, start + second * u2
    return [start.tolist(), a.tolist(), b.tolist(), start.tolist()]


def build_smooth_path(route, radius: float = ARC_RADIUS_M, step: float = PATH_STEP_M) -> list[tuple[float, float]]:
    """把折線路線的中間轉角換成圓弧，回傳間距約 step 的密集點列。起點與終點不圓角。"""
    def unit(a, b):
        d = math.dist(a, b)
        return ((b[0] - a[0]) / d, (b[1] - a[1]) / d)

    def line(a, b):
        n = max(1, int(math.dist(a, b) / step))
        return [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(1, n + 1)]

    path = [tuple(route[0])]
    for i in range(1, len(route) - 1):
        prev, corner, nxt = route[i - 1], route[i], route[i + 1]
        u_in, u_out = unit(prev, corner), unit(corner, nxt)
        turn = wrap(math.atan2(u_out[1], u_out[0]) - math.atan2(u_in[1], u_in[0]))
        if abs(turn) < 1e-3:
            path += line(path[-1], corner)
            continue
        # 與兩邊相切的圓弧：切點離轉角 radius·tan(|turn|/2)
        cut = min(radius * math.tan(abs(turn) / 2), 0.45 * math.dist(prev, corner), 0.45 * math.dist(corner, nxt))
        r = cut / math.tan(abs(turn) / 2)
        entry = (corner[0] - u_in[0] * cut, corner[1] - u_in[1] * cut)
        path += line(path[-1], entry)
        side = 1 if turn > 0 else -1
        center = (entry[0] - side * u_in[1] * r, entry[1] + side * u_in[0] * r)
        a0 = math.atan2(entry[1] - center[1], entry[0] - center[0])
        n = max(2, int(abs(turn) * r / step))
        path += [(center[0] + r * math.cos(a0 + turn * k / n), center[1] + r * math.sin(a0 + turn * k / n))
                 for k in range(1, n + 1)]
    path += line(path[-1], tuple(route[-1]))
    return path


def corner_spin_indices(path, corners) -> list[int]:
    """每個角落在平滑路線上最近的點的索引（由小到大）：車子走到那裡時原地轉一圈。"""
    return sorted(min(range(len(path)), key=lambda i: math.dist(path[i], c)) for c in corners)


def path_lookahead(path, index: int, position, lookahead: float, window: int = 40) -> tuple[int, tuple[float, float]]:
    """在 index 之後的 window 個點內找最近點作為新進度，再往前找距離 ≥ lookahead 的點。"""
    end = min(len(path), index + window)
    nearest = min(range(index, end), key=lambda k: math.dist(path[k], position))
    for k in range(nearest, len(path)):
        if math.dist(path[k], position) >= lookahead:
            return nearest, path[k]
    return nearest, path[-1]


class CollectDriver(Node):
    def __init__(self, route_world, start_xy_yaw, laps: int, timeout_s: float, summary_path: Path | None,
                 style: str = "stop_turn", speed: tuple[float, float, float] = (MIN_LINEAR, MAX_LINEAR, SPEED_PERIOD_S),
                 face_start: bool = False, cmd_topic: str = "/cmd_vel", search_window: int = 40,
                 corner_spin: bool = False, max_hold_s: float = 300.0):
        super().__init__("collect_driver", parameter_overrides=[Parameter("use_sim_time", value=True)])
        corners = route_world[1:] * laps
        self.start_xy_yaw = start_xy_yaw
        self.route_world = [tuple(route_world[0])] + [tuple(p) for p in corners]
        self.route = None  # 收到第一筆真值後依其座標系換算
        self.style = style
        self.speed = speed
        self.face_start = face_start   # 繞完後原地轉回出發時的朝向（迴環修正需要看到與出發時相同的畫面）
        # 找路線上最近點時往前看幾個點。路線很短又回到出發點時（暖機）要小：40 點（2 m）會涵蓋回程，
        # 一出發就以為走到終點（第一版暖機只走了 1.1 m，更新紀錄 023）
        self.search_window = search_window
        self.corner_spin = corner_spin
        self.spin_idx: list[int] = []
        self.spin_next = 0
        self.spin_turned = 0.0
        self.spin_last_yaw = 0.0
        self.path = None
        self.path_index = 0
        self.timeout_s = timeout_s
        self.summary_path = summary_path
        self.pose = None
        self.yaw = 0.0
        self.segment = 0
        self.state = "static_start"
        self.state_since = None
        self.started = None
        self.distance = 0.0
        self.last_xy = None
        self.done = False
        self.result = "running"
        self.cmd = self.create_publisher(Twist, cmd_topic, 10)
        self.create_subscription(Odometry, "/sim/truth_odom", self.on_truth, 20)
        self.guard_state = "ok"
        self.held_s = 0.0
        self.max_hold_s = max_hold_s
        self.last_tick = None
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(String, "/vio_guard/state", self.on_guard_state, latched)
        self.create_timer(0.05, self.tick)

    def now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def on_truth(self, msg: Odometry) -> None:
        p = msg.pose.pose
        xy, yaw = (p.position.x, p.position.y), yaw_from_quaternion(p.orientation)
        if self.route is None:
            # OdometryPublisher 的原點可能是世界原點或出生點，依第一筆判斷
            sx, sy, syaw = self.start_xy_yaw
            if math.dist(xy, (sx, sy)) < 0.3:
                origin = (0.0, 0.0, 0.0)
            elif math.dist(xy, (0.0, 0.0)) < 0.3:
                origin = (sx, sy, syaw)
            else:
                self.get_logger().error(f"無法判斷真值座標系：第一筆位置 {xy}")
                self.finish("bad_truth_frame")
                return
            self.route = [world_to_frame(pt, origin) for pt in self.route_world]
            if self.style == "smooth":
                self.path = build_smooth_path(self.route)
                if self.corner_spin:
                    self.spin_idx = corner_spin_indices(self.path, self.route[1:-1])
            self.truth_origin = origin
            self.start_yaw_frame = wrap(syaw - origin[2])
            self.get_logger().info(f"真值座標原點（世界座標）= {origin}")
        if self.last_xy is not None:
            self.distance += math.dist(xy, self.last_xy)
        self.last_xy = xy
        self.pose, self.yaw = xy, yaw

    def publish(self, linear: float = 0.0, angular: float = 0.0) -> None:
        msg = Twist()
        msg.linear.x = float(linear)
        msg.angular.z = float(max(-MAX_ANGULAR, min(MAX_ANGULAR, angular)))
        self.cmd.publish(msg)

    def set_state(self, state: str) -> None:
        self.state = state
        self.state_since = self.now_s()
        self.get_logger().info(f"[{self.segment}/{len(self.route) - 1}] {state}")

    def on_guard_state(self, msg: String) -> None:
        if msg.data != self.guard_state:   # 111：rs5_lap1_r2 停在原地 2000+ s 查不到原因，記下每次變化
            self.get_logger().info(f"vio_guard 狀態 {self.guard_state} → {msg.data}（累計停車等 VIO {self.held_s:.0f} s）")
        self.guard_state = msg.data

    def finish(self, result: str) -> None:
        self.publish()
        self.result = result
        self.done = True

    def tick(self) -> None:
        if self.done:
            return
        now = self.now_s()
        if self.pose is None or self.route is None or now <= 0:
            return
        if self.started is None:
            self.started = now
            self.state_since = now
        dt = 0.0 if self.last_tick is None else now - self.last_tick
        self.last_tick = now
        if self.guard_state != "ok":
            # VIO 失效恢復中：停車，所有計時往後延（逾時、狀態持續時間、速度曲線）
            self.publish()
            self.started += dt
            self.state_since += dt
            self.held_s += dt
            if self.held_s > self.max_hold_s:
                # 停車等待的時間不算逾時，沒有上限時 VIO 一直不回來就永遠卡住（只剩外層 timeout，111：rs5_lap1_r2 卡 67 分鐘）
                self.get_logger().error(f"累計停車等 VIO 超過 {self.max_hold_s:.0f} s（狀態 {self.guard_state}），結束建圖圈")
                self.finish("vio_hold_timeout")
            return
        if now - self.started > self.timeout_s:
            self.get_logger().error("逾時")
            self.finish("timeout")
            return
        elapsed = now - self.state_since

        if self.state == "static_start":
            self.publish()
            if elapsed >= STATIC_START_S:
                self.segment = 1
                self.set_state("follow" if self.style == "smooth" else "turn")
        elif self.state == "follow":
            self.path_index, (tx, ty) = path_lookahead(self.path, self.path_index, self.pose, LOOKAHEAD_M, self.search_window)
            self.segment = 1 + int(self.path_index / max(1, len(self.path) - 1) * (len(self.route) - 2))
            end = self.path[-1]
            if self.path_index >= len(self.path) - 3 and math.dist(self.pose, end) < ARRIVE_M:
                self.segment = len(self.route) - 1
                self.publish()
                self.set_state("face_start" if self.face_start else "static_end")
                return
            if self.spin_next < len(self.spin_idx) and self.path_index >= self.spin_idx[self.spin_next]:
                self.publish()
                self.spin_turned, self.spin_last_yaw = 0.0, self.yaw
                self.set_state("corner_spin")
                return
            error = wrap(math.atan2(ty - self.pose[1], tx - self.pose[0]) - self.yaw)
            # 前方 1 m 內有轉彎就降到圓弧速度
            ahead = self.path[min(len(self.path) - 1, self.path_index + int(1.0 / PATH_STEP_M))]
            bend = abs(wrap(math.atan2(ahead[1] - self.pose[1], ahead[0] - self.pose[0]) - self.yaw))
            linear = speed_profile(now - self.started, *self.speed) * max(0.0, math.cos(error))
            if bend > 0.3:
                linear = min(linear, ARC_SPEED)
            linear = min(linear, max(0.05, 0.6 * math.dist(self.pose, end)))
            self.publish(linear, 2.5 * error)
        elif self.state == "corner_spin":
            self.spin_turned += abs(wrap(self.yaw - self.spin_last_yaw))
            self.spin_last_yaw = self.yaw
            if self.spin_turned >= 2 * math.pi:
                self.publish()
                self.spin_next += 1
                self.set_state("follow")
            else:
                self.publish(0.0, CORNER_SPIN_RATE)
        elif self.state == "turn":
            target = self.route[self.segment]
            heading = math.atan2(target[1] - self.pose[1], target[0] - self.pose[0])
            error = wrap(heading - self.yaw)
            if abs(error) < TURN_DONE_RAD:
                self.set_state("drive")
            else:
                self.publish(0.0, 2.0 * error)
        elif self.state == "drive":
            start, end = self.route[self.segment - 1], self.route[self.segment]
            if math.dist(self.pose, end) < ARRIVE_M:
                self.set_state("pause")
                self.publish()
                return
            tx, ty = lookahead_point(start, end, self.pose, LOOKAHEAD_M)
            error = wrap(math.atan2(ty - self.pose[1], tx - self.pose[0]) - self.yaw)
            linear = speed_profile(now - self.started, *self.speed) * max(0.0, math.cos(error))
            # 快到終點時減速，避免衝過頭
            linear = min(linear, max(0.05, 0.6 * math.dist(self.pose, end)))
            self.publish(linear, 2.5 * error)
        elif self.state == "pause":
            self.publish()
            if elapsed >= CORNER_PAUSE_S:
                if self.segment + 1 < len(self.route):
                    self.segment += 1
                    self.set_state("turn")
                else:
                    self.set_state("face_start" if self.face_start else "static_end")
        elif self.state == "face_start":
            error = wrap(self.start_yaw_frame - self.yaw)
            if abs(error) < TURN_DONE_RAD:
                self.publish()
                self.set_state("static_end")
            else:
                self.publish(0.0, 1.5 * error)
        elif self.state == "static_end":
            self.publish()
            if elapsed >= STATIC_END_S:
                self.finish("completed")

    def summary(self) -> dict:
        return {"result": self.result, "segments_done": max(0, self.segment),
                "segments_total": len(self.route_world) - 1,
                "distance_m": round(self.distance, 3),
                "sim_duration_s": round(self.now_s() - self.started, 3) if self.started else 0.0,
                "held_for_vio_s": round(self.held_s, 1)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True, help="generate_world.py 產生的 .json")
    parser.add_argument("--laps", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=900.0, help="模擬時間上限（秒）")
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--max-hold", type=float, default=300.0, help="累計停車等 VIO 的上限（模擬秒），超過就結束")
    parser.add_argument("--style", choices=("stop_turn", "smooth"), default="stop_turn")
    parser.add_argument("--face-start", action="store_true", help="繞完後原地轉回出發時的朝向")
    parser.add_argument("--cmd-topic", default="/cmd_vel", help="閉環時設 /cmd_vel_safe，讓指令經過 vio_guard")
    parser.add_argument("--warmup", action="store_true",
                        help="暖機路線：從出發角沿第一段走 1.5 m、斜切到第二段 1.2 m 處、回到出發點（讓 VIO 先估出加速度計 bias）")
    parser.add_argument("--corner-spin", action="store_true", help="平滑路線經過中間的角落時原地轉一圈")
    parser.add_argument("--speed", type=float, nargs=3, default=(MIN_LINEAR, MAX_LINEAR, SPEED_PERIOD_S),
                        metavar=("LOW", "HIGH", "PERIOD"), help="速度曲線：最低、最高（m/s）與週期（s）")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if not manifest.get("loop_route_world"):
        raise SystemExit("場景不是 loop 版面，沒有資料收集路線")
    route = manifest["loop_route_world"]
    if args.warmup:
        route = warmup_route(route)
    rclpy.init()
    node = CollectDriver(route, manifest["start_xy_yaw"], args.laps,
                         args.timeout, args.summary, style=args.style,
                         speed=tuple(args.speed), face_start=args.face_start, cmd_topic=args.cmd_topic,
                         search_window=12 if args.warmup else 40, corner_spin=args.corner_spin,
                         max_hold_s=args.max_hold)
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        node.finish("interrupted")
    finally:
        for _ in range(5):
            node.publish()
            time.sleep(0.02)
        summary = {**node.summary(), "style": args.style, "speed_low_high_period": list(args.speed)}
        print(json.dumps(summary, ensure_ascii=False))
        if args.summary:
            args.summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0 if summary["result"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
