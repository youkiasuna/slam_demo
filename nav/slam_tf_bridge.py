"""SLAM 位姿 → Nav2 需要的 TF 與里程計。

輸入：SLAM 的 IMU 位姿（nav_msgs/Odometry，frame 為 SLAM 的 global）。
輸出：
  TF map → odom      由已知出發點決定（SLAM 的 global 視為 odom）；收到 /reloc/correction 時平滑套用修正
  TF odom → base_link 每筆 SLAM 位姿
  /slam/odom          nav_msgs/Odometry（odom → base_link）

SLAM 初始化時車子靜止在出發點，所以用第一筆位姿把 global 對齊到地圖：只對齊航向與平移（4 自由度），
因為 VIO 的 global 已經對齊重力。
"""

from __future__ import annotations

import math

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster


def quat_to_matrix(q) -> np.ndarray:
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def matrix_to_quat(r: np.ndarray) -> tuple[float, float, float, float]:
    w = math.sqrt(max(0.0, 1 + r[0, 0] + r[1, 1] + r[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + r[0, 0] - r[1, 1] - r[2, 2])) / 2, r[2, 1] - r[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - r[0, 0] + r[1, 1] - r[2, 2])) / 2, r[0, 2] - r[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - r[0, 0] - r[1, 1] + r[2, 2])) / 2, r[1, 0] - r[0, 1])
    return x, y, z, w


def se3(r: np.ndarray, t) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = r, t
    return m


def yaw_of(r: np.ndarray) -> float:
    return math.atan2(r[1, 0], r[0, 0])


def rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def map_from_global(t_global_base: np.ndarray, start_xy_yaw: tuple[float, float, float]) -> np.ndarray:
    """T_map_global：讓第一筆 base 位姿落在已知出發點（只調航向與平移）。"""
    x, y, yaw = start_xy_yaw
    r = rot_z(yaw - yaw_of(t_global_base[:3, :3]))
    p = np.array([x, y, 0.0]) - r @ np.array([t_global_base[0, 3], t_global_base[1, 3], 0.0])
    return se3(r, p)


def blend_correction(full: np.ndarray, alpha: float, t_map_global: np.ndarray) -> np.ndarray:
    """套用 alpha 比例的 4 自由度修正：alpha = 1 為完整修正，0 為不修正。"""
    yaw = yaw_of(full[:3, :3])
    r_full = rot_z(yaw)
    # 修正後與修正前的 map → odom
    target = se3(r_full, full[:3, 3]) @ t_map_global
    r = rot_z(yaw_of(t_map_global[:3, :3]) + alpha * yaw)
    t = (1 - alpha) * t_map_global[:3, 3] + alpha * target[:3, 3]
    t[2] = t_map_global[2, 3]
    return se3(r, t)


def to_transform(m: np.ndarray, parent: str, child: str, stamp) -> TransformStamped:
    t = TransformStamped()
    t.header.stamp = stamp
    t.header.frame_id, t.child_frame_id = parent, child
    t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = (float(v) for v in m[:3, 3])
    q = matrix_to_quat(m[:3, :3])
    t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = q
    return t


class SlamTfBridge(Node):
    def __init__(self) -> None:
        super().__init__("slam_tf_bridge")
        self.declare_parameter("slam_odom_topic", "/ov_msckf/odomimu")
        self.declare_parameter("imu_xyz_in_base", [0.0, 0.0, 0.08])
        self.declare_parameter("start_xy_yaw", [0.0, 0.0, 0.0])
        self.declare_parameter("correction_smoothing", 0.5)
        self.t_imu_base = np.linalg.inv(se3(np.eye(3), self.get_parameter("imu_xyz_in_base").value))
        self.start = tuple(self.get_parameter("start_xy_yaw").value)
        self.t_map_global = None
        self.tf = TransformBroadcaster(self)
        self.static_tf = StaticTransformBroadcaster(self)
        self.odom_pub = self.create_publisher(Odometry, "/slam/odom", 20)
        self.smoothing = self.get_parameter("correction_smoothing").value
        self.create_subscription(Odometry, self.get_parameter("slam_odom_topic").value, self.on_slam, 50)
        self.create_subscription(PoseStamped, "/reloc/correction", self.on_correction, 10)
        self.corrections = 0

    def on_correction(self, msg: PoseStamped) -> None:
        """重新定位的修正量（左乘到 map 座標）；只取航向與平移，依 smoothing 部分套用。"""
        if self.t_map_global is None:
            return
        q, p = msg.pose.orientation, msg.pose.position
        full = se3(quat_to_matrix(q), (p.x, p.y, 0.0))
        a = self.smoothing
        self.t_map_global = blend_correction(full, a, self.t_map_global)
        self.corrections += 1

    def on_slam(self, msg: Odometry) -> None:
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        t_global_base = se3(quat_to_matrix(q), (p.x, p.y, p.z)) @ self.t_imu_base
        if self.t_map_global is None:
            self.t_map_global = map_from_global(t_global_base, self.start)
            self.get_logger().info(f"map → odom 已設定（出發點 {self.start}）")
        self.last_global_base = t_global_base
        self.tf.sendTransform([to_transform(self.t_map_global, "map", "odom", msg.header.stamp),
                               to_transform(t_global_base, "odom", "base_link", msg.header.stamp)])
        odom = Odometry()
        odom.header.stamp = msg.header.stamp
        odom.header.frame_id, odom.child_frame_id = "odom", "base_link"
        tr = to_transform(t_global_base, "odom", "base_link", msg.header.stamp).transform
        odom.pose.pose.position.x, odom.pose.pose.position.y, odom.pose.pose.position.z = (
            tr.translation.x, tr.translation.y, tr.translation.z)
        odom.pose.pose.orientation = tr.rotation
        odom.pose.covariance = msg.pose.covariance
        # OpenVINS 的 twist 在 IMU 座標；IMU 與 base_link 軸向相同、平移很小，直接沿用
        odom.twist = msg.twist
        self.odom_pub.publish(odom)


def main() -> int:
    rclpy.init()
    node = SlamTfBridge()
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
