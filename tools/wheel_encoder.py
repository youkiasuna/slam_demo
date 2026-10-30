"""模擬輪速編碼器（更新紀錄 058）：Gazebo 後輪關節角度 → 量化成脈衝數 → 前進速度，發布 /wheel/odom（nav_msgs/Odometry 的 twist.linear.x）。

和實車 ESP32 數脈衝一樣：只看得到整數脈衝，速度是最近 window 秒的脈衝差除以時間（時間戳放在視窗中間）；
脈衝 → 速度直接用實車 hw/esp32_bridge.py 的 TickSpeed（更新紀錄 060），模擬驗證的就是實車跑的那段程式。
輪胎打滑、滑移轉向的側滑來自 Gazebo 物理；輪徑誤差用 radius_scale 模擬（沒校準的輪徑）。

  python tools/wheel_encoder.py --ros-args -p use_sim_time:=true -p counts_per_rev:=1320
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import JointState

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hw"))
from esp32_bridge import TickSpeed  # noqa: E402

WHEEL_RADIUS_M = 0.065   # 與 sim/templates/world.sdf 相同


def ticks(angle_rad: float, counts_per_rev: int) -> int:
    return math.floor(angle_rad * counts_per_rev / (2 * math.pi))


class WheelEncoder(Node):
    def __init__(self) -> None:
        super().__init__("wheel_encoder")
        self.cpr = int(self.declare_parameter("counts_per_rev", 1320).value)     # 霍爾編碼器 11 PPR × 減速 30 × 4 倍頻
        window = float(self.declare_parameter("window_s", 0.1).value)
        period = float(self.declare_parameter("period_s", 0.02).value)           # 50 Hz
        radius = WHEEL_RADIUS_M * float(self.declare_parameter("radius_scale", 1.02).value)
        self.speed = TickSpeed(self.cpr, radius, window, period)
        self.left = self.declare_parameter("left_joint", "rear_left_wheel_joint").value
        self.right = self.declare_parameter("right_joint", "rear_right_wheel_joint").value
        self.pub = self.create_publisher(Odometry, "/wheel/odom", 20)
        self.create_subscription(JointState, "/wheel/joint_states", self.on_joints, 50)

    def on_joints(self, msg: JointState) -> None:
        try:
            angle_l = msg.position[msg.name.index(self.left)]
            angle_r = msg.position[msg.name.index(self.right)]
        except ValueError:
            return
        t = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        res = self.speed.add(t, ticks(angle_l, self.cpr), ticks(angle_r, self.cpr))
        if res is None:
            return
        mid, speed = res
        out = Odometry()
        out.header.stamp.sec = int(mid)
        out.header.stamp.nanosec = int((mid - int(mid)) * 1e9)
        out.header.frame_id = "odom"
        out.child_frame_id = "base_link"
        out.twist.twist.linear.x = speed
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
