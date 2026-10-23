"""資料收集駕駛：沿 loop 走廊繞圈，產生給 SLAM 比較用的錄影。

用 Gazebo 真值位姿開車（只為了安全地走完固定路線），真值不會進入 SLAM 的輸入。
速度週期變化並在每個轉角停車、原地轉：地面車等速直線時 VIO 尺度不可觀，需要加減速激勵。
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter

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


def speed_profile(t: float) -> float:
    mid = (MAX_LINEAR + MIN_LINEAR) / 2
    amp = (MAX_LINEAR - MIN_LINEAR) / 2
    return mid + amp * math.sin(2 * math.pi * t / SPEED_PERIOD_S)


class CollectDriver(Node):
    def __init__(self, route_world, start_xy_yaw, laps: int, timeout_s: float, summary_path: Path | None):
        super().__init__("collect_driver", parameter_overrides=[Parameter("use_sim_time", value=True)])
        corners = route_world[1:] * laps
        self.start_xy_yaw = start_xy_yaw
        self.route_world = [tuple(route_world[0])] + [tuple(p) for p in corners]
        self.route = None  # 收到第一筆真值後依其座標系換算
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
        self.cmd = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_subscription(Odometry, "/sim/truth_odom", self.on_truth, 20)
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
            self.truth_origin = origin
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
        if now - self.started > self.timeout_s:
            self.get_logger().error("逾時")
            self.finish("timeout")
            return
        elapsed = now - self.state_since

        if self.state == "static_start":
            self.publish()
            if elapsed >= STATIC_START_S:
                self.segment = 1
                self.set_state("turn")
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
            linear = speed_profile(now - self.started) * max(0.0, math.cos(error))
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
                    self.set_state("static_end")
        elif self.state == "static_end":
            self.publish()
            if elapsed >= STATIC_END_S:
                self.finish("completed")

    def summary(self) -> dict:
        return {"result": self.result, "segments_done": max(0, self.segment),
                "segments_total": len(self.route_world) - 1,
                "distance_m": round(self.distance, 3),
                "sim_duration_s": round(self.now_s() - self.started, 3) if self.started else 0.0}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True, help="generate_world.py 產生的 .json")
    parser.add_argument("--laps", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=900.0, help="模擬時間上限（秒）")
    parser.add_argument("--summary", type=Path, default=None)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if not manifest.get("loop_route_world"):
        raise SystemExit("場景不是 loop 版面，沒有資料收集路線")
    rclpy.init()
    node = CollectDriver(manifest["loop_route_world"], manifest["start_xy_yaw"], args.laps,
                         args.timeout, args.summary)
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        node.finish("interrupted")
    finally:
        for _ in range(5):
            node.publish()
            time.sleep(0.02)
        summary = node.summary()
        print(json.dumps(summary, ensure_ascii=False))
        if args.summary:
            args.summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0 if summary["result"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
