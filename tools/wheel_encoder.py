"""模擬輪速編碼器（更新紀錄 058）：Gazebo 後輪關節角度 → 量化成脈衝數 → 前進速度，發布 /wheel/odom（nav_msgs/Odometry 的 twist.linear.x）。

和實車 ESP32 數脈衝一樣：只看得到整數脈衝，速度是最近 window 秒的脈衝差除以時間（時間戳放在視窗中間）。
輪胎打滑、滑移轉向的側滑來自 Gazebo 物理；輪徑誤差用 radius_scale 模擬（沒校準的輪徑）。

  python tools/wheel_encoder.py --ros-args -p use_sim_time:=true -p counts_per_rev:=1320
"""

from __future__ import annotations

import math
from collections import deque

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import JointState

WHEEL_RADIUS_M = 0.065   # 與 sim/templates/world.sdf 相同


def ticks(angle_rad: float, counts_per_rev: int) -> int:
    return math.floor(angle_rad * counts_per_rev / (2 * math.pi))


def speed_from_ticks(d_left: int, d_right: int, dt: float, counts_per_rev: int, radius_m: float) -> float:
    """左右平均的前進速度（m/s）。"""
    return 0.5 * (d_left + d_right) * 2 * math.pi / counts_per_rev * radius_m / dt


class WheelEncoder(Node):
    def __init__(self) -> None:
        super().__init__("wheel_encoder")
        self.cpr = int(self.declare_parameter("counts_per_rev", 1320).value)     # 霍爾編碼器 11 PPR × 減速 30 × 4 倍頻
        self.window = float(self.declare_parameter("window_s", 0.1).value)
        self.period = float(self.declare_parameter("period_s", 0.02).value)      # 50 Hz
        self.radius = WHEEL_RADIUS_M * float(self.declare_parameter("radius_scale", 1.02).value)
        self.left = self.declare_parameter("left_joint", "rear_left_wheel_joint").value
        self.right = self.declare_parameter("right_joint", "rear_right_wheel_joint").value
        self.history: deque[tuple[float, int, int]] = deque()
        self.last_pub = -math.inf
        self.pub = self.create_publisher(Odometry, "/wheel/odom", 20)
        self.create_subscription(JointState, "/wheel/joint_states", self.on_joints, 50)

    def on_joints(self, msg: JointState) -> None:
        try:
            angle_l = msg.position[msg.name.index(self.left)]
            angle_r = msg.position[msg.name.index(self.right)]
        except ValueError:
            return
        t = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        if self.history and t <= self.history[-1][0]:
            return
        self.history.append((t, ticks(angle_l, self.cpr), ticks(angle_r, self.cpr)))
        while len(self.history) > 2 and self.history[1][0] <= t - self.window:
            self.history.popleft()
        t0, l0, r0 = self.history[0]
        if t - self.last_pub < self.period or t - t0 < 0.5 * self.window:
            return
        self.last_pub = t
        out = Odometry()
        mid = 0.5 * (t0 + t)
        out.header.stamp.sec = int(mid)
        out.header.stamp.nanosec = int((mid - int(mid)) * 1e9)
        out.header.frame_id = "odom"
        out.child_frame_id = "base_link"
        out.twist.twist.linear.x = speed_from_ticks(self.history[-1][1] - l0, self.history[-1][2] - r0, t - t0,
                                                    self.cpr, self.radius)
        self.pub.publish(out)


def main() -> int:
    rclpy.init()
    node = WheelEncoder()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
