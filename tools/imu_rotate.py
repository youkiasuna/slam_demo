"""離線播舊錄影時把 IMU 轉回車身方向（075）：/imu/data_raw → 繞 z 轉 yaw_deg → /imu/data。

2026-11-26 前的實車錄影 car.yaml 的 imu.axes 填成 "x,y,z"，但晶片 Y 箭頭朝前，錄到的 IMU 前進方向在 y 軸
（車身 = Rz(−90°) · 錄到的）。OpenVINS 的輪速更新假設 IMU 座標 = 車身座標，所以要先轉正（scripts/run_openvins.sh 的 OV_IMU_YAW）。
用法：python tools/imu_rotate.py --ros-args -p yaw_deg:=-90 [-p use_sim_time:=true]
"""

from __future__ import annotations

import math


def rotate_z(v: tuple[float, float, float], yaw: float) -> tuple[float, float, float]:
    c, s = math.cos(yaw), math.sin(yaw)
    return (c * v[0] - s * v[1], s * v[0] + c * v[1], v[2])


def main() -> int:
    import rclpy
    from rcl_interfaces.msg import ParameterDescriptor
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Imu

    class ImuRotate(Node):
        def __init__(self) -> None:
            super().__init__("imu_rotate")
            # 允許整數（命令列 yaw_deg:=-90 會被當成 INTEGER）
            p = self.declare_parameter("yaw_deg", 0.0, ParameterDescriptor(dynamic_typing=True))
            self.yaw = math.radians(float(p.value))
            qos = QoSProfile(depth=400, reliability=ReliabilityPolicy.RELIABLE)
            self.pub = self.create_publisher(Imu, "/imu/data", qos)
            self.create_subscription(Imu, "/imu/data_raw", self.on_imu, qos)

        def on_imu(self, m: Imu) -> None:
            a, w = m.linear_acceleration, m.angular_velocity
            a.x, a.y, a.z = rotate_z((a.x, a.y, a.z), self.yaw)
            w.x, w.y, w.z = rotate_z((w.x, w.y, w.z), self.yaw)
            self.pub.publish(m)

    rclpy.init()
    node = ImuRotate()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, Exception):
        pass
    finally:
        try:
            node.destroy_node()
            rclpy.try_shutdown()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
