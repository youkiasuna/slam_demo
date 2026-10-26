"""即時建圖節點：深度影像 + TF（map → camera_optical_frame）→ /map（nav_msgs/OccupancyGrid）。

另外把每張深度影像取樣成點雲（相機座標）：/camera/obstacle_points_local 一直發布，給 local costmap 的障礙層與 collision monitor；
/camera/obstacle_points 只在錨定時發布，給 global costmap（更新紀錄 039）。障礙層與 collision monitor 負責即時近距離避障：即時看到的障礙物是相對於車子的，不受全域地圖漂移影響。

點雲與建圖分開：收到深度立刻發布點雲；地圖整合由計時器只處理最新一張（舊的丟掉）。否則整合跟不上
深度頻率時，訊息在佇列裡堆積，點雲會晚 1–2 秒，collision monitor 判定來源過期而反覆煞車（更新紀錄 012）。

單執行緒：012 曾把整合放到另一條執行緒，但同一程序裡另一條執行緒忙著處理 /clock、TF 等回呼時，
numpy 整合每個小運算都要重新搶 GIL，閉環中一張從約 40 ms 變成 1.4–2.1 s，只整合到一成的深度（更新紀錄 016）。
整合向量化後一張約 40 ms，單執行緒即可。TF 還沒到就把這張留著下次再試（不能阻塞等待），超過 1 秒才放棄。

迴環修正：建圖圈期間每張整合過的深度另存一份降取樣（每 4 像素取 1，float16）與位姿；收到 /reloc/loop_closed
後依走過的距離比例修正位姿，從頭重建地圖（與 relocalizer 修正關鍵幀用同一個公式）。

建圖圈後凍結（~/freeze，run_nav_sim.sh 的 FREEZE_MAP=1）：導航中定位差 0.3 m 時，同一個障礙物會在錯的位置再畫一次，
車子路線旁出現假的 occupied 格；這些格子在靜態層裡，Nav2 的清除 costmap 清不掉，還會讓 relocalizer 擋掉修回來的修正
（b25_s42_2：卡住 2 分鐘、3 個目標中止，更新紀錄 029）。凍結後地圖只剩建圖圈的結果，即時看到的障礙物交給 costmap 的障礙層。
只鎖已知格子（freeze_mode:=known，FREEZE_MAP=2）：建圖圈判定為 free / occupied 的格子不再改，導航中的深度只補建圖圈還是
unknown 的格子（房間內部）。不凍結時，定位差 0.3–0.4 m 的深度會把建圖圈畫對的障礙物用 free 射線擦掉（b34_s33：
障礙物右端 0.25 m 被擦掉，3 s 後車子擦過那個角，間距 0.01 m，更新紀錄 041）。
VIO 失效回滾：VIO 發散到 vio_guard 判定失效之間有幾秒，這段整合進地圖的深度位姿是錯的。收到 /vio_guard/reset 時
把地圖還原到 rollback_s 秒之前：每 snapshot_period_s 秒存一份地圖快照，回滾時取截止時間前最後一份，
再重播快照之後、截止時間之前的紀錄（更新紀錄 017）。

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
from std_msgs.msg import Bool, Empty, String
from rclpy.duration import Duration
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from sensor_msgs_py import point_cloud2
from std_srvs.srv import SetBool, Trigger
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


def replay_records(mapper: OccupancyMapper, records, intrinsics, robot_radius: float, correction=None) -> None:
    """把降取樣深度紀錄 (深度, T_map_cam, base xy, 走過距離, 時間戳) 整合進 mapper。
    correction(dist) 回傳要左乘到位姿上的修正（迴環用）；None 表示不修正。"""
    params = mapper.params
    mapper.params = dataclasses.replace(params, pixel_stride=max(1, params.pixel_stride // RECORD_STRIDE))
    intr = record_intrinsics(intrinsics)
    try:
        for depth, t_map_cam, xy, dist, _stamp in records:
            c = np.eye(4) if correction is None else correction(dist)
            mapper.integrate(depth.astype(np.float32), intr, c @ t_map_cam)
            q = c @ np.array([xy[0], xy[1], 0.0, 1.0])
            mapper.mark_free_disk((q[0], q[1]), robot_radius)
    finally:
        mapper.params = params


@dataclasses.dataclass
class Snapshot:
    stamp: float        # 已整合的最後一張深度的時間戳
    logodds: np.ndarray
    frames: int
    n_record: int       # 當時紀錄的張數


class MapHistory:
    """定期的地圖快照，讓地圖能還原到某個時間點之前（VIO 失效回滾）。"""

    def __init__(self, period_s: float = 10.0):
        self.period_s = period_s
        self.snapshots: list[Snapshot] = []

    def maybe_snapshot(self, mapper: OccupancyMapper, stamp: float, n_record: int) -> None:
        if not self.snapshots or stamp - self.snapshots[-1].stamp >= self.period_s:
            self.snapshots.append(Snapshot(stamp, mapper.logodds.copy(), mapper.frames, n_record))

    def clear(self) -> None:
        self.snapshots = []

    def rollback(self, mapper: OccupancyMapper, records: list, cutoff: float, intrinsics, robot_radius: float) -> list:
        """地圖還原成只含時間戳 < cutoff 的深度；回傳保留的紀錄。
        紀錄停止後（已滿或迴環之後）整合的深度沒有紀錄可重播，只能還原到快照。"""
        while self.snapshots and self.snapshots[-1].stamp >= cutoff:
            self.snapshots.pop()
        if self.snapshots:
            snap = self.snapshots[-1]
            mapper.logodds[:] = snap.logodds
            mapper.frames = snap.frames
            start = snap.n_record
        else:
            mapper.logodds[:] = 0.0
            mapper.frames = 0
            start = 0
        replay = [r for r in records[start:] if r[4] < cutoff]
        replay_records(mapper, replay, intrinsics, robot_radius)
        mapper.restore_locked()   # 沒有快照時上面歸零了
        return records[:start] + replay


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
        self.declare_parameter("integrate_period", 0.05)   # 檢查週期；TF 晚到時能盡快重試
        self.declare_parameter("cloud_stride", 8)
        self.declare_parameter("cloud_max_range", 3.0)
        self.declare_parameter("record_max_frames", 3000)   # 約 10 分鐘（5 Hz），每張約 38 KB
        self.declare_parameter("rollback_s", 5.0)           # VIO 失效時丟掉這麼多秒內整合的深度
        self.declare_parameter("snapshot_period_s", 10.0)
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
        # local costmap（odom）與 collision monitor（base）用的點雲：不受 map 錨定影響，恢復期間也發布，
        # 恢復掃描轉一圈看到的障礙物才會留在 local costmap（更新紀錄 039）
        self.cloud_local_pub = self.create_publisher(PointCloud2, "/camera/obstacle_points_local", qos_profile_sensor_data)
        self.cloud_stride, self.cloud_max_range = g("cloud_stride"), g("cloud_max_range")
        self.create_subscription(CameraInfo, g("camera_info_topic"), self.on_info, 10)
        self.latest_depth = None
        self.anchored = True   # VIO 重啟到重新錨定之間，位姿相對地圖是錯的，暫停整合
        self.frozen = False    # 凍結後不再整合深度、不回滾（點雲照常發布）
        self.freeze_mode = self.declare_parameter("freeze_mode", "all").value   # all：全部凍結；known：只鎖已知格子
        self.create_subscription(Bool, "/slam/anchored", lambda m: setattr(self, "anchored", m.data), 10)
        sensor_group, map_group = MutuallyExclusiveCallbackGroup(), MutuallyExclusiveCallbackGroup()
        self.create_subscription(Image, g("depth_topic"), self.on_depth, qos_profile_sensor_data,
                                 callback_group=sensor_group)
        self.create_timer(g("integrate_period"), self.integrate_latest, callback_group=map_group)
        self.create_timer(g("publish_period"), self.publish_map, callback_group=map_group)
        self.skipped = 0
        self.stats = {"depth_in": 0, "integrated": 0, "tf_skipped": 0, "replaced": 0, "integrate_s": 0.0, "tf_wait_s": 0.0}
        self.create_timer(20.0, self.report, callback_group=map_group)
        # 迴環修正與失效回滾用的紀錄：(降取樣深度, T_map_cam, base 的 xy, 走過的距離, 時間戳)
        self.record: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, float]] = []
        self.recording = True
        self.record_max = g("record_max_frames")
        self.rollback_s = g("rollback_s")
        self.history = MapHistory(g("snapshot_period_s"))
        self.create_subscription(String, "/reloc/loop_closed", self.on_loop_closed, latched, callback_group=map_group)
        self.create_subscription(Empty, "/vio_guard/reset", self.on_vio_reset, 10, callback_group=map_group)
        self.create_service(Trigger, "~/clear", self.on_clear, callback_group=map_group)
        self.create_service(SetBool, "~/freeze", self.on_freeze, callback_group=map_group)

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
        cloud = point_cloud2.create_cloud_xyz32(header, pts)
        self.cloud_local_pub.publish(cloud)
        if self.anchored:   # 未錨定時位姿相對地圖是錯的，global costmap 會標出錯位的障礙物
            self.cloud_pub.publish(cloud)

    def on_depth(self, msg: Image) -> None:
        if self.intrinsics is None or msg.encoding != "32FC1":
            return
        depth = np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.step // 4)[:, : msg.width]
        self.publish_cloud(depth, msg)
        self.stats["depth_in"] += 1
        if self.latest_depth is not None:
            self.stats["replaced"] += 1   # 上一張還沒整合（或還在等 TF）就被新的取代
        self.latest_depth = (depth, msg.header.stamp)   # 建圖只處理最新一張

    def integrate_latest(self) -> None:
        item = self.latest_depth
        if self.frozen:
            self.latest_depth = None
            return
        if item is None or not self.anchored:
            return
        depth, stamp_msg = item
        stamp = Time.from_msg(stamp_msg)
        t0 = time.monotonic()
        try:
            t_cam = self.tf_buffer.lookup_transform(self.map_frame, self.camera_frame, stamp)
            t_base = self.tf_buffer.lookup_transform(self.map_frame, self.base_frame, stamp)
        except TransformException:
            # VIO 位姿通常比深度晚幾十毫秒到：先留著，下次計時器再試；太舊才放棄
            if (self.get_clock().now() - stamp).nanoseconds > 1e9:
                self.latest_depth = None
                self.skipped += 1
                self.stats["tf_skipped"] += 1
            return
        self.latest_depth = None
        t1 = time.monotonic()
        self.stats["tf_wait_s"] += t1 - t0
        t_map_cam = transform_to_matrix(t_cam)
        self.mapper.integrate(depth, self.intrinsics, t_map_cam)
        self.stats["integrated"] += 1
        self.stats["integrate_s"] += time.monotonic() - t1
        base = transform_to_matrix(t_base)
        self.mapper.mark_free_disk((base[0, 3], base[1, 3]), self.robot_radius)
        stamp_s = stamp.nanoseconds * 1e-9
        if self.recording and len(self.record) < self.record_max:
            xy = base[:2, 3].copy()
            dist = self.record[-1][3] + float(np.linalg.norm(xy - self.record[-1][2])) if self.record else 0.0
            self.record.append((record_depth(depth), t_map_cam, xy, dist, stamp_s))
        self.history.maybe_snapshot(self.mapper, stamp_s, len(self.record))

    def on_vio_reset(self, _msg: Empty) -> None:
        """VIO 失效：地圖回滾到 rollback_s 秒之前（失效前幾秒的位姿已經在發散）。"""
        self.latest_depth = None
        if self.intrinsics is None or self.mapper.frames == 0 or self.frozen:
            return
        cutoff = self.get_clock().now().nanoseconds * 1e-9 - self.rollback_s
        t0 = time.monotonic()
        before = self.mapper.frames
        self.record = self.history.rollback(self.mapper, self.record, cutoff, self.intrinsics, self.robot_radius)
        self.get_logger().warn(f"VIO 失效：地圖回滾到 {self.rollback_s:.0f} 秒前（整合張數 {before} → {self.mapper.frames}，"
                               f"{time.monotonic() - t0:.1f} s）")
        self.publish_map()

    def report(self) -> None:
        st = self.stats
        n = max(st["integrated"], 1)
        self.get_logger().info(f"20 s 統計：深度 {st['depth_in']}、整合 {st['integrated']}、TF 查不到 {st['tf_skipped']}、"
                               f"未整合就被取代 {st['replaced']}；整合平均 {1e3 * st['integrate_s'] / n:.0f} ms、"
                               f"查 TF 共 {st['tf_wait_s']:.2f} s")
        self.stats = {k: 0 if isinstance(v, int) else 0.0 for k, v in st.items()}

    def on_clear(self, _request, response):
        """暖機繞完後清空地圖重新建圖（更新紀錄 023）：暖機時 VIO 的 bias 還沒估好，那段的地圖不用。"""
        self.mapper = OccupancyMapper(self.spec, self.mapper.params)
        self.record = []
        self.recording = True
        self.history.clear()
        self.latest_depth = None
        response.success = True
        response.message = "地圖已清空"
        self.get_logger().info(response.message)
        return response

    def on_freeze(self, request, response):
        response.success = True
        if self.freeze_mode == "known":
            if request.data:
                n = self.mapper.lock_known()
                response.message = f"地圖鎖住已知的 {n} 格，其餘照常更新（已整合 {self.mapper.frames} 張）"
            else:
                self.mapper.locked = self.mapper.locked_vals = None
                response.message = "地圖解除鎖定"
            self.get_logger().info(response.message)
            return response
        self.frozen = bool(request.data)
        response.message = f"地圖{'凍結' if self.frozen else '恢復更新'}（已整合 {self.mapper.frames} 張）"
        self.get_logger().info(response.message)
        return response

    def on_loop_closed(self, msg: String) -> None:
        """依迴環修正量重建地圖。只做一次；之後不再記錄。"""
        if not self.record:
            return
        d = json.loads(msg.data)
        t0 = time.monotonic()
        self.recording = False
        total = max(self.record[-1][3], 1e-6)
        rebuilt = OccupancyMapper(self.spec, self.mapper.params)
        replay_records(rebuilt, self.record, self.intrinsics, self.robot_radius,
                       lambda dist: partial_loop_correction(d["center"], d["shift_xy"], d["yaw"], min(dist / total, 1.0)))
        self.mapper.logodds, self.mapper.frames = rebuilt.logodds, rebuilt.frames
        self.history.clear()   # 修正前的快照不能再用來回滾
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
