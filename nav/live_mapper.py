"""即時建圖節點：深度影像 + TF（map → camera_optical_frame）→ /map（nav_msgs/OccupancyGrid）。

另外把每張深度影像取樣成點雲 /camera/obstacle_points（相機座標），給 Nav2 的障礙層與 collision monitor
做即時近距離避障：即時看到的障礙物是相對於車子的，不受全域地圖漂移影響。

點雲與建圖分開：收到深度立刻發布點雲；地圖整合由計時器只處理最新一張（舊的丟掉），
兩者在不同執行緒。否則整合跟不上深度頻率時，訊息在佇列裡堆積，點雲會晚 1–2 秒，
collision monitor 判定來源過期而反覆煞車（更新紀錄 012）。

迴環修正：建圖圈期間每張整合過的深度另存一份降取樣（每 4 像素取 1，float16）與位姿；收到 /reloc/loop_closed
後依走過的距離比例修正位姿，從頭重建地圖（與 relocalizer 修正關鍵幀用同一個公式）。

深度來源由參數決定：模擬時可用 Gazebo 真值深度（上限基準），部署時改成單目深度模型的輸出。
相機位姿從 TF 查，所以位姿來源就是 slam_tf_bridge 發布的 SLAM 位姿。
"""

from __future__ import annotations

import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import Bool, String
from rclpy.duration import Duration
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from sensor_msgs_py import point_cloud2
from tf2_ros import Buffer, TransformException, TransformListener

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mapping.occupancy import GridSpec, MapperParams, OccupancyMapper  # noqa: E402
from nav.slam_tf_bridge import partial_loop_correction, quat_to_matrix, se3  # noqa: E402

RECORD_STRIDE = 4   # 迴環重建用的深度降取樣倍數


def record_depth(depth: np.ndarray) -> np.ndarray:
    """每 RECORD_STRIDE 像素取一點（從第 0 個像素起），float16 省記憶體。
    重播時 pixel_stride 為原本的 1/RECORD_STRIDE（8 → 2），取到的正好是原圖第 4 + 8k 個像素，與即時建圖相同。"""
    return depth[::RECORD_STRIDE, ::RECORD_STRIDE].astype(np.float16)


def record_intrinsics(intrinsics: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """降取樣後影像的內參：原像素 S·i 對應新像素 i。"""
    fx, fy, cx, cy = intrinsics
    return fx / RECORD_STRIDE, fy / RECORD_STRIDE, cx / RECORD_STRIDE, cy / RECORD_STRIDE


def transform_to_matrix(tf) -> np.ndarray:
    t, q = tf.transform.translation, tf.transform.rotation
    return se3(quat_to_matrix(q), (t.x, t.y, t.z))


class LiveMapper(Node):
    def __init__(self) -> None:
        super().__init__("live_mapper")
        self.declare_parameter("depth_topic", "/sim/depth")
        self.declare_parameter("camera_info_topic", "/camera/camera_info")
        self.declare_parameter("camera_frame", "camera_optical_frame")
        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("map_frame", "map")
        self.declare_parameter("resolution", 0.05)
        self.declare_parameter("origin_xy", [-4.5, -4.5])
        self.declare_parameter("size_xy", [180, 180])
        self.declare_parameter("pixel_stride", 8)
        self.declare_parameter("max_range", 4.0)
        self.declare_parameter("robot_radius", 0.2)
        self.declare_parameter("publish_period", 1.0)
        self.declare_parameter("integrate_period", 0.2)
        self.declare_parameter("cloud_stride", 8)
        self.declare_parameter("cloud_max_range", 3.0)
        self.declare_parameter("record_max_frames", 3000)   # 約 10 分鐘（5 Hz），每張約 38 KB
        g = lambda name: self.get_parameter(name).value
        self.spec = GridSpec(g("resolution"), tuple(g("origin_xy")), tuple(int(v) for v in g("size_xy")))
        self.mapper = OccupancyMapper(self.spec, MapperParams(pixel_stride=g("pixel_stride"), max_range=g("max_range")))
        self.camera_frame, self.base_frame, self.map_frame = g("camera_frame"), g("base_frame"), g("map_frame")
        self.robot_radius = g("robot_radius")
        self.intrinsics = None
        self.tf_buffer = Buffer(cache_time=Duration(seconds=10.0))
        self.tf_listener = TransformListener(self.tf_buffer, self)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.map_pub = self.create_publisher(OccupancyGrid, "/map", latched)
        self.cloud_pub = self.create_publisher(PointCloud2, "/camera/obstacle_points", qos_profile_sensor_data)
        self.cloud_stride, self.cloud_max_range = g("cloud_stride"), g("cloud_max_range")
        self.create_subscription(CameraInfo, g("camera_info_topic"), self.on_info, 10)
        self.latest_depth = None
        self.anchored = True   # VIO 重啟到重新錨定之間，位姿相對地圖是錯的，暫停整合
        self.create_subscription(Bool, "/slam/anchored", lambda m: setattr(self, "anchored", m.data), 10)
        sensor_group, map_group = MutuallyExclusiveCallbackGroup(), MutuallyExclusiveCallbackGroup()
        self.create_subscription(Image, g("depth_topic"), self.on_depth, qos_profile_sensor_data,
                                 callback_group=sensor_group)
        self.create_timer(g("integrate_period"), self.integrate_latest, callback_group=map_group)
        self.create_timer(g("publish_period"), self.publish_map, callback_group=map_group)
        self.skipped = 0
        # 迴環修正用的紀錄：(降取樣深度, T_map_cam, base 的 xy, 走過的距離)
        self.record: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
        self.recording = True
        self.record_max = g("record_max_frames")
        self.create_subscription(String, "/reloc/loop_closed", self.on_loop_closed, 10, callback_group=map_group)

    def on_info(self, msg: CameraInfo) -> None:
        if self.intrinsics is None:
            self.intrinsics = (msg.k[0], msg.k[4], msg.k[2], msg.k[5])
            self.get_logger().info(f"相機內參 {self.intrinsics}")

    def publish_cloud(self, depth: np.ndarray, msg: Image) -> None:
        fx, fy, cx, cy = self.intrinsics
        s = self.cloud_stride
        v, u = np.mgrid[s // 2:depth.shape[0]:s, s // 2:depth.shape[1]:s]
        z = depth[v, u]
        ok = np.isfinite(z) & (z > 0.1) & (z < self.cloud_max_range)
        pts = np.stack([(u[ok] - cx) / fx * z[ok], (v[ok] - cy) / fy * z[ok], z[ok]], axis=1).astype(np.float32)
        header = msg.header
        header.frame_id = self.camera_frame
        self.cloud_pub.publish(point_cloud2.create_cloud_xyz32(header, pts))

    def on_depth(self, msg: Image) -> None:
        if self.intrinsics is None or msg.encoding != "32FC1":
            return
        depth = np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.step // 4)[:, : msg.width]
        if self.anchored:   # 未錨定時位姿相對地圖是錯的，點雲會在 costmap 標出錯位的障礙物
            self.publish_cloud(depth, msg)
        self.latest_depth = (depth, msg.header.stamp)   # 建圖只處理最新一張

    def integrate_latest(self) -> None:
        item, self.latest_depth = self.latest_depth, None
        if item is None or not self.anchored:
            return
        depth, stamp_msg = item
        stamp = Time.from_msg(stamp_msg)
        try:
            t_cam = self.tf_buffer.lookup_transform(self.map_frame, self.camera_frame, stamp, Duration(seconds=0.2))
            t_base = self.tf_buffer.lookup_transform(self.map_frame, self.base_frame, stamp, Duration(seconds=0.05))
        except TransformException:
            self.skipped += 1
            return
        t_map_cam = transform_to_matrix(t_cam)
        self.mapper.integrate(depth, self.intrinsics, t_map_cam)
        base = transform_to_matrix(t_base)
        self.mapper.mark_free_disk((base[0, 3], base[1, 3]), self.robot_radius)
        if self.recording and len(self.record) < self.record_max:
            xy = base[:2, 3].copy()
            dist = self.record[-1][3] + float(np.linalg.norm(xy - self.record[-1][2])) if self.record else 0.0
            self.record.append((record_depth(depth), t_map_cam, xy, dist))

    def on_loop_closed(self, msg: String) -> None:
        """依迴環修正量重建地圖。只做一次；之後不再記錄。"""
        if not self.record:
            return
        d = json.loads(msg.data)
        t0 = time.monotonic()
        self.recording = False
        total = max(self.record[-1][3], 1e-6)
        intr = record_intrinsics(self.intrinsics)
        params = dataclasses.replace(self.mapper.params, pixel_stride=max(1, self.mapper.params.pixel_stride // RECORD_STRIDE))
        rebuilt = OccupancyMapper(self.spec, params)
        for depth, t_map_cam, xy, dist in self.record:
            c = partial_loop_correction(d["center"], d["shift_xy"], d["yaw"], min(dist / total, 1.0))
            rebuilt.integrate(depth.astype(np.float32), intr, c @ t_map_cam)
            p = c @ np.array([xy[0], xy[1], 0.0, 1.0])
            rebuilt.mark_free_disk((p[0], p[1]), self.robot_radius)
        self.mapper.logodds, self.mapper.frames = rebuilt.logodds, rebuilt.frames
        self.get_logger().info(f"迴環修正：用 {len(self.record)} 張深度重建地圖（{time.monotonic() - t0:.1f} s）")
        self.record = []
        self.publish_map()

    def publish_map(self) -> None:
        if self.mapper.frames == 0:
            return
        grid = OccupancyGrid()
        grid.header.stamp = self.get_clock().now().to_msg()
        grid.header.frame_id = self.map_frame
        grid.info.resolution = self.spec.resolution
        grid.info.width, grid.info.height = self.spec.size_xy
        grid.info.origin.position.x, grid.info.origin.position.y = self.spec.origin_xy
        grid.info.origin.orientation.w = 1.0
        grid.data = self.mapper.grid().flatten().tolist()
        self.map_pub.publish(grid)


def main() -> int:
    rclpy.init()
    node = LiveMapper()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
