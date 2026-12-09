"""SLAM 位姿 → Nav2 需要的 TF 與里程計。

輸入：SLAM 的 IMU 位姿（nav_msgs/Odometry，frame 為 SLAM 的 global）。
輸出：
  TF map → odom      由已知出發點決定（SLAM 的 global 視為 odom）；收到 /reloc/correction 時平滑套用修正
  TF odom → base_link 每筆 SLAM 位姿，平面約束：z 固定為 base_link 離地高度，其餘 5 個自由度照 VIO
  TF odom → vio_global 每筆一起發布，只有 z 平移：VIO 原本的 global 座標（VIO 3D 特徵點用這個座標系），
                       使 vio_global → base_link 恰好等於 VIO 的原始位姿

建圖與障礙層的高度門檻都假設 z = 0 是地面。VIO 的 global 原點在 IMU 初始化的位置，而且 z 會漂移
（更新紀錄 014：導航中漂了 0.16 m，地板被當成障礙物），所以室內平地上直接把 base_link 的高度固定。
  /slam/odom          nav_msgs/Odometry（odom → base_link）

SLAM 初始化時車子靜止在出發點，所以用第一筆位姿把 global 對齊到地圖：只對齊航向與平移（4 自由度），
因為 VIO 的 global 已經對齊重力。
"""

from __future__ import annotations

import math

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped
from std_msgs.msg import Bool, Empty
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from tf2_ros import TransformBroadcaster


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


def planar_odom(t_vio_base: np.ndarray, base_height: float) -> tuple[np.ndarray, np.ndarray]:
    """回傳 (T_odom_vio, T_odom_base)。T_odom_vio 只有 z 平移，讓 base_link 的 z 等於離地高度；
    T_odom_vio⁻¹ · T_odom_base 恰好是 VIO 的原始位姿。"""
    t_odom_vio = se3(np.eye(3), (0.0, 0.0, base_height - t_vio_base[2, 3]))
    return t_odom_vio, t_odom_vio @ t_vio_base


def partial_loop_correction(center_xy, shift_xy, yaw: float, f: float) -> np.ndarray:
    """迴環修正的部分套用（4 自由度，左乘到 map 座標）。完整修正 D 把 p 映到 c + s + R(p − c)，
    c 是偵測到迴環時車子的位置；比例 f 時用 c + f·s + R(f·yaw)(p − c)。f = 0 不動，f = 1 為完整修正。
    建圖圈上的位姿依走過的距離比例 f 修正（漂移大致隨距離累積）。"""
    c = np.array([center_xy[0], center_xy[1], 0.0])
    r = rot_z(f * yaw)
    return se3(r, c + f * np.array([shift_xy[0], shift_xy[1], 0.0]) - r @ c)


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
        self.declare_parameter("max_rate_hz", 50.0)
        self.declare_parameter("base_height_m", 0.067)   # base_link 離地高度（Gazebo 車模；實車需實測）   # OpenVINS 位姿約 150–200 Hz，Nav2 用不到，降頻省 CPU
        self.t_imu_base = np.linalg.inv(se3(np.eye(3), self.get_parameter("imu_xyz_in_base").value))
        self.start = tuple(self.get_parameter("start_xy_yaw").value)
        self.t_map_global = None
        self.tf = TransformBroadcaster(self)
        self.odom_pub = self.create_publisher(Odometry, "/slam/odom", 20)
        # 出發點（map 座標，latched）：網頁儀表板在建圖圈標出來、算離出發點多遠（110）。
        # map → odom 由出發點決定，所以這就是車子出發時的位姿；VIO 初始化前車子可能已經在動，不能拿第一筆 TF 當出發點
        from rclpy.qos import DurabilityPolicy, QoSProfile
        start_pub = self.create_publisher(PoseStamped, "/slam/start_pose", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        sp = PoseStamped()
        sp.header.frame_id = "map"
        sp.pose.position.x, sp.pose.position.y = float(self.start[0]), float(self.start[1])
        sp.pose.orientation.z, sp.pose.orientation.w = math.sin(self.start[2] / 2), math.cos(self.start[2] / 2)
        start_pub.publish(sp)
        self._start_pub = start_pub
        self.smoothing = self.get_parameter("correction_smoothing").value
        self.min_period = 1.0 / self.get_parameter("max_rate_hz").value
        self.last_stamp = -1.0
        self.base_height = self.get_parameter("base_height_m").value
        self.create_subscription(Odometry, self.get_parameter("slam_odom_topic").value, self.on_slam, 50)
        self.create_subscription(PoseStamped, "/reloc/correction", self.on_correction, 10)
        # VIO 重啟後的重新錨定（vio_guard → reset；relocalizer → anchor）
        self.anchored = True
        self.anchored_pub = self.create_publisher(Bool, "/slam/anchored", 10)
        self.create_subscription(Empty, "/vio_guard/reset", self.on_reset, 10)
        self.create_subscription(PoseStamped, "/reloc/anchor", self.on_anchor, 10)
        self.corrections = 0

    def on_reset(self, _msg: Empty) -> None:
        """VIO 重啟：新的 global 座標與舊的無關，保留目前的 map → odom 直到收到新錨點。"""
        self.anchored = False
        self.last_stamp = -1.0
        self.anchored_pub.publish(Bool(data=False))
        self.get_logger().warn("VIO 重啟，等待重新錨定")

    def on_anchor(self, msg: PoseStamped) -> None:
        """relocalizer 在全域模式求得的 map → odom（4 自由度）。"""
        q, p = msg.pose.orientation, msg.pose.position
        self.t_map_global = se3(rot_z(yaw_of(quat_to_matrix(q))), (p.x, p.y, 0.0))
        self.anchored = True
        self.anchored_pub.publish(Bool(data=True))
        self.get_logger().info(f"重新錨定：map → odom = ({p.x:.2f}, {p.y:.2f})")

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
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.t_map_global is not None and stamp - self.last_stamp < self.min_period:
            return
        self.last_stamp = stamp
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        t_odom_vio, t_global_base = planar_odom(se3(quat_to_matrix(q), (p.x, p.y, p.z)) @ self.t_imu_base,
                                                self.base_height)   # 以下的 global 指 odom（z = 0 為地面）
        if self.t_map_global is None and self.anchored:
            self.t_map_global = map_from_global(t_global_base, self.start)
            self.get_logger().info(f"map → odom 已設定（出發點 {self.start}，高度修正 {t_odom_vio[2, 3]:+.3f} m）")
        self.last_global_base = t_global_base
        tfs = [to_transform(t_global_base, "odom", "base_link", msg.header.stamp),
               to_transform(t_odom_vio, "odom", "vio_global", msg.header.stamp)]
        if self.t_map_global is not None:
            tfs.insert(0, to_transform(self.t_map_global, "map", "odom", msg.header.stamp))
        # 113：載入地圖包開機時 VIO 還沒輸出就收到 reset（vio_guard 開機盲掃），沒有 map → odom 可發；
        # 之前直接 to_transform(None) 讓整個節點當掉（rs9_flowB4），之後 /slam/odom 沒了、relocalizer 永遠「等待 VIO 位姿」
        self.tf.sendTransform(tfs)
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
