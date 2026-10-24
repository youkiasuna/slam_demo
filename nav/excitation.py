"""導航時注入速度激勵：讓單目 VIO 在導航中仍有足夠的加減速，尺度才可觀。

訂閱控制器輸出 /cmd_vel_nav，線速度與角速度同時乘上 1 + A·sin(2πt/T) 後發布到 /cmd_vel_exc
（再交給 collision monitor）。兩者乘同一個係數，路徑曲率不變，車子仍沿著 Nav2 規劃的路徑走，只是忽快忽慢。
原地旋轉（|v| 很小）時不調整。

輸出的線速度不低於 min_output（同樣等比例放大角速度，曲率不變）。demo_interior10 接近目標時控制器降到 0.07 m/s、
再乘上激勵最低到 0.04 m/s，VIO 在這種速度下把車速估成真值的一半左右，20 秒內漂了 1.27 m（更新紀錄 019）。
"""

from __future__ import annotations

import math

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node


def excitation_factor(t: float, amplitude: float, period: float) -> float:
    return 1.0 + amplitude * math.sin(2 * math.pi * t / period)


def apply_floor(linear: float, angular: float, floor: float) -> tuple[float, float]:
    """|linear| < floor 時把線速度與角速度等比例放大到 |linear| = floor。"""
    if linear == 0.0 or abs(linear) >= floor:
        return linear, angular
    s = floor / abs(linear)
    return linear * s, angular * s


class Excitation(Node):
    def __init__(self) -> None:
        super().__init__("excitation")
        self.declare_parameter("amplitude", 0.5)
        self.declare_parameter("period_s", 3.0)
        self.declare_parameter("min_linear", 0.03)
        self.declare_parameter("min_output", 0.08)
        self.amplitude = self.get_parameter("amplitude").value
        self.min_output = self.get_parameter("min_output").value
        self.period = self.get_parameter("period_s").value
        self.min_linear = self.get_parameter("min_linear").value
        self.pub = self.create_publisher(Twist, "/cmd_vel_exc", 10)
        self.create_subscription(Twist, "/cmd_vel_nav", self.on_cmd, 10)

    def on_cmd(self, msg: Twist) -> None:
        out = Twist()
        out.linear, out.angular = msg.linear, msg.angular
        if abs(msg.linear.x) >= self.min_linear:
            k = excitation_factor(self.get_clock().now().nanoseconds * 1e-9, self.amplitude, self.period)
            out.linear.x, out.angular.z = apply_floor(msg.linear.x * k, msg.angular.z * k, self.min_output)
        self.pub.publish(out)


def main() -> int:
    rclpy.init()
    node = Excitation()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
