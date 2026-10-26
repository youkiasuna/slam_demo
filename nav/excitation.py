"""導航時注入速度激勵：讓單目 VIO 在導航中仍有足夠的加減速，尺度才可觀。

訂閱控制器輸出 /cmd_vel_nav，線速度與角速度同時乘上 1 + A·sin(2πt/T) 後發布到 /cmd_vel_exc
（再交給 collision monitor）。兩者乘同一個係數，路徑曲率不變，車子仍沿著 Nav2 規劃的路徑走，只是忽快忽慢。
原地旋轉（|v| 很小）時不調整。

控制器的線速度先提高到至少 min_output（同樣等比例放大角速度，曲率不變），再乘上激勵係數。demo_interior10 接近目標時
控制器降到 0.07 m/s、再乘上激勵最低到 0.04 m/s，VIO 把車速估成真值的一半左右，20 秒內漂了 1.27 m（更新紀錄 019）。
019 第一版是「先乘激勵、再設下限」：控制器給 0.05 m/s 時乘完全部低於下限，輸出是固定的 0.08 m/s、完全沒有加減速，
單目 VIO 的尺度不可觀，b6_gt4 24 秒內漂了 1.64 m（VIO 估 0.01–0.06、真值 0.08，更新紀錄 021）。
"""

from __future__ import annotations

import math

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node


def excitation_factor(t: float, amplitude: float, period: float) -> float:
    return 1.0 + amplitude * math.sin(2 * math.pi * t / period)


def excite(linear: float, angular: float, k: float, floor: float, max_angular: float = 0.8) -> tuple[float, float]:
    """先把速度提高到下限，再乘激勵係數 k：低速時仍有加減速。"""
    v, w = apply_floor(linear, angular, floor, max_angular)
    return v * k, w * k


def apply_floor(linear: float, angular: float, floor: float, max_angular: float = 0.8) -> tuple[float, float]:
    """|linear| < floor 時把線速度與角速度等比例放大到 |linear| = floor，但放大後的 |角速度| 不超過
    max(max_angular, 原本的 |角速度|)。MPPI 常給「小線速度 + 大角速度」（0.03 m/s、0.8 rad/s），等比例放大到 0.10 m/s 時
    角速度變成 2.7 rad/s，超出車子能力與 collision monitor 速度多邊形的範圍（b8mppi_gt1 擦撞，更新紀錄 022）。"""
    if linear == 0.0 or abs(linear) >= floor:
        return linear, angular
    s = floor / abs(linear)
    if angular != 0.0:
        s = max(1.0, min(s, max(max_angular, abs(angular)) / abs(angular)))
    return linear * s, angular * s


class Excitation(Node):
    def __init__(self) -> None:
        super().__init__("excitation")
        self.declare_parameter("amplitude", 0.5)
        # 2 s（原本 3 s）：單目 VIO 的尺度要靠加減速才可觀。重啟後的 VIO 段，10 s 內前進速度變化量 ∫|dv| < 1 m/s 的視窗尺度誤差
        # 中位 0.096，≥ 1 m/s 的 0.026；0.05–0.15 m/s、週期 3 s 的激勵每 10 s 只有約 0.67 m/s，週期 2 s 約 1.0 m/s，
        # 加速度峰值 0.16 m/s²，在車子的 0.6 m/s² 內（更新紀錄 042）
        self.declare_parameter("period_s", 2.0)
        self.declare_parameter("min_linear", 0.03)
        self.declare_parameter("min_output", 0.10)   # 乘激勵前的下限：輸出在 0.05–0.15 m/s 之間變化
        self.declare_parameter("max_angular", 0.8)   # 套下限時角速度最多放大到這裡（控制器的 wz_max / 原地旋轉速度）
        self.amplitude = self.get_parameter("amplitude").value
        self.min_output = self.get_parameter("min_output").value
        self.max_angular = self.get_parameter("max_angular").value
        self.period = self.get_parameter("period_s").value
        self.min_linear = self.get_parameter("min_linear").value
        self.pub = self.create_publisher(Twist, "/cmd_vel_exc", 10)
        self.create_subscription(Twist, "/cmd_vel_nav", self.on_cmd, 10)

    def on_cmd(self, msg: Twist) -> None:
        out = Twist()
        out.linear, out.angular = msg.linear, msg.angular
        if abs(msg.linear.x) >= self.min_linear:
            k = excitation_factor(self.get_clock().now().nanoseconds * 1e-9, self.amplitude, self.period)
            out.linear.x, out.angular.z = excite(msg.linear.x, msg.angular.z, k, self.min_output, self.max_angular)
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
