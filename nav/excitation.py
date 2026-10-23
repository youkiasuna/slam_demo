"""導航時注入速度激勵：讓單目 VIO 在導航中仍有足夠的加減速，尺度才可觀。

訂閱控制器輸出 /cmd_vel_nav，線速度與角速度同時乘上 1 + A·sin(2πt/T) 後發布到 /cmd_vel_exc
（再交給 collision monitor）。兩者乘同一個係數，路徑曲率不變，車子仍沿著 Nav2 規劃的路徑走，只是忽快忽慢。
原地旋轉（|v| 很小）時不調整。
"""

from __future__ import annotations

import math

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node


def excitation_factor(t: float, amplitude: float, period: float) -> float:
    return 1.0 + amplitude * math.sin(2 * math.pi * t / period)


class Excitation(Node):
    def __init__(self) -> None:
        super().__init__("excitation")
        self.declare_parameter("amplitude", 0.5)
        self.declare_parameter("period_s", 3.0)
        self.declare_parameter("min_linear", 0.03)
        self.amplitude = self.get_parameter("amplitude").value
        self.period = self.get_parameter("period_s").value
        self.min_linear = self.get_parameter("min_linear").value
        self.pub = self.create_publisher(Twist, "/cmd_vel_exc", 10)
        self.create_subscription(Twist, "/cmd_vel_nav", self.on_cmd, 10)

    def on_cmd(self, msg: Twist) -> None:
        out = Twist()
        out.linear, out.angular = msg.linear, msg.angular
        if abs(msg.linear.x) >= self.min_linear:
            k = excitation_factor(self.get_clock().now().nanoseconds * 1e-9, self.amplitude, self.period)
            out.linear.x = msg.linear.x * k
            out.angular.z = msg.angular.z * k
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
