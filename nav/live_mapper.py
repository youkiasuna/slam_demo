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
再重播快照之後、截止時間之前的紀錄（更新紀錄 017）。重新錨定（/slam/anchored 變回 True）後 anchor_settle_s 內時間戳的深度
不整合：slam_tf_bridge 下一則 /slam/odom 才發新的 map → odom，第一張會用舊的錨點、畫在差幾公尺的地方（更新紀錄 084）。

掃描比對（scan_match:=1 只記錄、2 套用，更新紀錄 046）：凍結後，每 scan_match_period_s 秒把一張深度的障礙點和建圖圈鎖住的
occupied 格比對（mapping/scan_match.py）。連續 scan_match_agree_n 次通過檢查、而且算出來的修正一致，才發布 /reloc/correction
（slam_tf_bridge 和 ORB 的修正一樣只套用 smoothing 比例）。各次比對用的 map → odom 可能不同（中間有其他修正），
所以每次先換算成「修正後的 map → odom」再比較。

深度來源由參數決定：模擬時可用 Gazebo 真值深度（上限基準），部署時改成單目深度模型的輸出。
相機位姿從 TF 查，所以位姿來源就是 slam_tf_bridge 發布的 SLAM 位姿。
"""

from __future__ import annotations

import dataclasses
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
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
from mapping.scan_match import (LikelihoodField, ScanMatchParams, correction_matrix, match, observable_correction,  # noqa: E402
                                scan_points)
from nav.posegraph import correction_matrix2, interpolate_corrections  # noqa: E402
from nav.slam_tf_bridge import matrix_to_quat, partial_loop_correction, quat_to_matrix, se3, yaw_of  # noqa: E402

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
    correction(dist, stamp) 回傳要左乘到位姿上的修正（迴環用）；None 表示不修正。"""
    params = mapper.params
    mapper.params = dataclasses.replace(params, pixel_stride=max(1, params.pixel_stride // RECORD_STRIDE))
    intr = record_intrinsics(intrinsics)
    try:
        for depth, t_map_cam, xy, dist, stamp in records:
            c = np.eye(4) if correction is None else correction(dist, stamp)
            mapper.integrate(depth.astype(np.float32), intr, c @ t_map_cam)
            q = c @ np.array([xy[0], xy[1], 0.0, 1.0])
            mapper.mark_free_disk((q[0], q[1]), robot_radius)
    finally:
        mapper.params = params


def clear_driven_path(mapper: OccupancyMapper, records, radius: float, correction=None) -> None:
    """全部深度整合完之後，再把車子走過的地方清成 free（更新紀錄 130）。replay_records 逐張清的圓盤會被之後的深度畫回障礙
    （12-16 explore1216：迴環修正後走過的位置仍有 1.6% 在障礙格）。半徑只取車身半寬左右：位姿有誤差時清太大會清掉真的牆。"""
    for _depth, _t_map_cam, xy, dist, stamp in records:
        c = np.eye(4) if correction is None else correction(dist, stamp)
        q = c @ np.array([xy[0], xy[1], 0.0, 1.0])
        mapper.mark_free_disk((q[0], q[1]), radius)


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


def scan_ok(r, min_points: int, min_inliers: int, min_drop: float) -> bool:
    """單次掃描比對是否可信：點夠多、對得上的點夠多、最佳解夠尖（不是沿牆可滑動的退化情況）、比不修正好。"""
    return (r is not None and r.points >= min_points and r.inliers >= min_inliers and r.min_drop >= min_drop
            and r.score > r.score_zero)


def agreed_correction(targets: list[np.ndarray], t_map_odom_now: np.ndarray, here, max_m: float, max_deg: float):
    """targets：各次比對求得的「修正後 map → odom」。換算成相對目前 map → odom、以 here 為中心的 (位移, 航向)，
    全部互相差不到 max_m / max_deg 時回傳平均值，否則 None。"""
    inv = np.linalg.inv(t_map_odom_now)
    p = np.array([here[0], here[1], 0.0, 1.0])
    shifts, yaws = [], []
    for t in targets:
        c = t @ inv
        shifts.append((c @ p)[:2] - p[:2])
        yaws.append(yaw_of(c[:3, :3]))
    shifts, yaws = np.array(shifts), np.array(yaws)
    if (np.linalg.norm(shifts - shifts.mean(axis=0), axis=1).max() > max_m / 2
            or np.degrees(yaws.max() - yaws.min()) > max_deg):
        return None
    return shifts.mean(axis=0), float(yaws.mean())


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
        # /slam/anchored 變回 True 後，這麼久之前時間戳的深度不整合：slam_tf_bridge 收到錨點後，下一則 /slam/odom
        # 才發新的 map → odom，之前時間戳查到的是舊的（更新紀錄 084）
        self.declare_parameter("anchor_settle_s", 1.0)
        g = lambda name: self.get_parameter(name).value
        self.spec = GridSpec(g("resolution"), tuple(g("origin_xy")), tuple(int(v) for v in g("size_xy")))
        self.mapper = OccupancyMapper(self.spec, MapperParams(pixel_stride=g("pixel_stride"), max_range=g("max_range")))
        self.camera_frame, self.base_frame, self.map_frame = g("camera_frame"), g("base_frame"), g("map_frame")
        self.robot_radius = g("robot_radius")
        # 迴環修正重建後依走過的路清一次（clear_driven_path）；0.10 = 車身半寬 0.08 + 2 cm，沒有量測依據；0 = 不清
        self.path_clear_radius = self.declare_parameter("path_clear_radius", 0.10).value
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
        self.anchor_settle_s = self.get_parameter("anchor_settle_s").value
        self.settle_until = -math.inf   # 重新錨定後，這個時間（深度時間戳）之前的深度不整合（on_anchored）
        self.create_subscription(Bool, "/slam/anchored", self.on_anchored, 10)
        sensor_group, map_group = MutuallyExclusiveCallbackGroup(), MutuallyExclusiveCallbackGroup()
        self.create_subscription(Image, g("depth_topic"), self.on_depth, qos_profile_sensor_data,
                                 callback_group=sensor_group)
        self.create_timer(g("integrate_period"), self.integrate_latest, callback_group=map_group)
        self.create_timer(g("publish_period"), self.publish_map, callback_group=map_group)
        self.skipped = 0
        self.stats = {"depth_in": 0, "integrated": 0, "tf_skipped": 0, "replaced": 0, "unverified": 0, "still": 0,
                      "settle": 0, "integrate_s": 0.0, "tf_wait_s": 0.0}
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
        # 掃描比對（更新紀錄 046）
        self.scan_mode = self.declare_parameter("scan_match", 0).value   # 0 關、1 只記錄、2 發布修正
        self.scan_period = self.declare_parameter("scan_match_period_s", 0.5).value
        self.scan_min_points = self.declare_parameter("scan_match_min_points", 30).value
        self.scan_min_inliers = self.declare_parameter("scan_match_min_inliers", 25).value
        self.scan_min_drop = self.declare_parameter("scan_match_min_drop", 0.1).value
        self.scan_partial = bool(self.declare_parameter("scan_match_partial", False).value)   # 只修可觀的分量（050）
        self.scan_agree_n = self.declare_parameter("scan_match_agree_n", 3).value
        self.scan_agree_s = self.declare_parameter("scan_match_agree_window_s", 3.0).value
        self.scan_agree_m = self.declare_parameter("scan_match_agree_m", 0.06).value
        self.scan_agree_deg = self.declare_parameter("scan_match_agree_deg", 2.0).value
        self.scan_min_apply_m = self.declare_parameter("scan_match_min_apply_m", 0.04).value
        self.scan_min_apply_deg = self.declare_parameter("scan_match_min_apply_deg", 1.0).value
        # 太大的掃描修正不發布（交給 ORB）：b54、b56 發布過的最大 0.23 m / 4.4°；比對用導航層的 b57、b58 出現 0.35–0.58 m、
        # −8° 的錯誤修正（b58_s11 把位姿推偏 0.55–0.8 m 約 150 s、擦到障礙物，更新紀錄 055）
        self.scan_max_apply_m = self.declare_parameter("scan_match_max_apply_m", 0.25).value
        self.scan_max_apply_deg = self.declare_parameter("scan_match_max_apply_deg", 4.0).value
        self.scan_params = ScanMatchParams()
        self.field = None          # 建圖圈 occupied 格的 likelihood field，凍結時建立
        # 建圖圈中的掃描比對（scan_lap，需要 scan_match 2）：深度和「幾秒前的地圖」比對，邊建圖邊修正 VIO 漂移（像雷射 SLAM）。
        # b42_s33 建圖圈地圖南半部和真值完全一致、北半部偏 0.22–0.54 m（迴環修正只量到 0.24 m、-2.5°，照距離線性分攤修不掉局部變形），
        # 導航時對這張地圖比對只會把車子對到錯的地方
        self.scan_lap = bool(self.declare_parameter("scan_lap", False).value)
        # 離線分析用：凍結後每 depth_dump_period_s 秒存一張降取樣深度與估計的相機位姿（每 60 s 寫一次檔），空字串不存
        self.depth_dump = self.declare_parameter("depth_dump", "").value
        self.depth_dump_period = self.declare_parameter("depth_dump_period_s", 2.0).value
        # 離線分析用：迴環修正時把建圖圈的深度紀錄（降取樣深度、位姿、走過距離）和修正量存檔，可以離線用不同參數重建地圖
        self.lap_dump = self.declare_parameter("lap_dump", "").value
        self.dump_items: list[tuple[float, np.ndarray, np.ndarray]] = []
        self.last_dump = -math.inf
        self.last_dump_write = time.monotonic()
        self.lap_ref = None
        self.lap_ref_t = -math.inf
        self.last_scan = -1e9
        self.scan_targets: list[tuple[float, np.ndarray]] = []
        self.scan_stats = {"tried": 0, "ok": 0, "published": 0, "ms": 0.0}
        self.corr_pub = self.create_publisher(PoseStamped, "/reloc/correction", 10)
        # 位姿確認（scan_match 2：凍結後只在確認過的位姿下寫地圖，見 integrate_latest）
        self.verify_window_s = self.declare_parameter("verify_window_s", 5.0).value
        self.verify_scan_m = self.declare_parameter("verify_scan_m", 0.05).value
        self.verify_scan_deg = self.declare_parameter("verify_scan_deg", 1.5).value
        self.verify_corr_m = self.declare_parameter("verify_corr_m", 0.10).value
        self.verified_t = -math.inf
        self.last_base_xy = None
        # 導航中怎麼寫地圖（凍結 known 且 scan_match 2 時，更新紀錄 055）：
        #   verified        ：位姿最近確認過才用估計位姿寫（046，預設）
        #   registered      ：這張深度和地圖比對完整通過時，用比對修正後的位姿寫（先對準再寫，像雷射 SLAM）；之後 write_hold_s 秒內
        #                     （中間沒有收到其他修正）沿用同一個修正寫，VIO 短時間內準
        #   registered_orb  ：registered，再加上 2 s 內有小修正（ORB / 掃描，在車子處 ≤ verify_corr_m）時用估計位姿寫
        #   registered_verified：registered，其餘照 verified（位姿 verify_window_s 內確認過）用估計位姿寫。b56（registered）
        #                     假障礙少 75%，但房間內部大片沒寫到（障礙物邊界覆蓋 0.24 → 0.15）
        # 新模式都略過「位姿和上次寫入相差 < write_min_move_m 且 < write_min_turn_deg」的張：靜止時 VIO 慢漂（arrow_user2 停著 400 s 漂 0.7 m），
        # 重複寫同一個視角只會把漂移畫進去
        self.map_write = self.declare_parameter("map_write", "verified").value
        self.write_min_move = self.declare_parameter("write_min_move_m", 0.05).value
        self.write_min_turn = math.radians(self.declare_parameter("write_min_turn_deg", 3.0).value)
        self.write_hold = self.declare_parameter("write_hold_s", 2.0).value
        # 對準修正太大的不當成對準（可能對錯位置，寫進導航層會變成之後錯誤修正的來源，b58_s11）
        self.write_reg_max_m = self.declare_parameter("write_reg_max_m", 0.15).value
        self.write_reg_max_deg = self.declare_parameter("write_reg_max_deg", 3.0).value
        self.small_corr_t = -math.inf
        self.last_write = None
        self.last_reg = (-math.inf, None)
        # 掃描比對也用導航中記住的格子（scan_nav_layer，更新紀錄 055）：建圖圈很少看到房間內部，只看到一面牆時沿牆方向不可觀，
        # 比對一直不通過（arrow_user2 t 381–504 偏 0.21 m）。只用 nav_layer_delay_s 秒前的地圖快照（不和剛寫的自己比），
        # log-odds ≥ nav_layer_logodds（至少兩次命中）才算 occupied
        self.scan_nav_layer = bool(self.declare_parameter("scan_nav_layer", False).value)
        self.nav_layer_thr = self.declare_parameter("nav_layer_logodds", 1.6).value
        self.nav_layer_delay = self.declare_parameter("nav_layer_delay_s", 6.0).value
        self.lap_occ = self.lap_known = None
        # 導航層只收「比對對準過」的張（registered 寫入的），不收用估計位姿寫的：b57（registered_verified + 導航層用整張地圖）
        # 估計位姿畫歪的格子變成比對參考，比對把位姿拉向畫歪的地方，0.2 m 內 22 → 16、有一次接觸
        self.reg_mapper = OccupancyMapper(self.spec, self.mapper.params)
        self.nav_snaps: list[tuple[float, np.ndarray]] = []
        self.nav_field_t = -math.inf
        self.create_subscription(PoseStamped, "/reloc/correction", self.on_correction, 10, callback_group=map_group)

        # 地圖包（099）：map_save = 凍結時把 log-odds 存到這個 .npz；map_load = 開機讀入、直接凍結（不跑建圖圈、不記錄）
        self.map_save = self.declare_parameter("map_save", "").value
        self.map_load = self.declare_parameter("map_load", "").value
        scan_save = self.declare_parameter("scan_save", "").value   # 140：載入地圖後補掃，凍結時另存到這裡（不覆蓋 map_load）
        self.scan_save = ""
        # 148：載入地圖後，未知的格子不等「位姿確認過」就照建圖時一樣寫（鎖住的已知格不會被改；原地圖檔不覆蓋）。
        # 12-17 實車補掃 2 分鐘只寫了 22 張，灰色區域不會變
        self.fill_unknown = self.declare_parameter("fill_unknown", True).value
        self.anchored_once = False   # 開機定位（False → True）過了才補寫
        # 160 / 163：地圖鎖住之後邊開邊更新，以鏡頭現在看到的為準（163，使用者要求）：不等位姿確認（seen_window_s 0）、
        # 1 m 內、射線高度 0.12 m 以下看到約 2 次加障礙、看穿約 3 次清掉，累積值夾在 ±2（反向幾次就翻回來）。位姿偏掉時會畫歪 / 清掉真的牆，
        # 原地圖檔不覆蓋、即時避障不靠這張圖。這些值沒有量測依據
        self.seen_occupied = self.declare_parameter("seen_occupied_logodds", 1.6).value
        self.seen_free = self.declare_parameter("seen_free_logodds", -1.2).value
        self.seen_window_s = self.declare_parameter("seen_window_s", 0.0).value   # > 0：只用位姿這麼久內確認過的畫面
        self.live_update = self.declare_parameter("live_update", bool(self.map_load)).value
        self.seen = (OccupancyMapper(self.spec, dataclasses.replace(self.mapper.params, clear_max_z=0.12, max_range=1.0, clamp=(-2.0, 2.0)))
                     if self.live_update else None)
        self.seen_pose, self.seen_t = None, -math.inf
        self.seen_added = self.seen_removed = 0
        if self.map_load:
            self.load_map_package(self.map_load)
        self.scan_save = scan_save   # 載入時的那次凍結不存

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

    def on_anchored(self, msg: Bool) -> None:
        """slam_tf_bridge 的錨定狀態。重新錨定（False → True）後 anchor_settle_s 內時間戳的深度不整合。"""
        if msg.data and not self.anchored:
            self.settle_until = self.get_clock().now().nanoseconds * 1e-9 + self.anchor_settle_s
            self.anchored_once = True
        self.anchored = msg.data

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
        if self.frozen and self.field is None:
            self.latest_depth = None
            return
        if item is None or not self.anchored:
            return
        depth, stamp_msg = item
        stamp = Time.from_msg(stamp_msg)
        if stamp.nanoseconds * 1e-9 < self.settle_until:   # 剛重新錨定：這張可能查到舊的 map → odom（更新紀錄 084）
            self.latest_depth = None
            self.stats["settle"] += 1
            return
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
        base = transform_to_matrix(t_base)
        stamp_s = stamp.nanoseconds * 1e-9
        if (self.scan_lap and self.field is None and self.scan_mode == 2 and self.recording
                and stamp_s - self.last_scan >= self.scan_period):
            ref = self.lap_reference(stamp_s)
            if ref is not None:
                self.last_scan = stamp_s
                self.scan_match(depth, t_map_cam, base, stamp, field=ref)
        reg = None
        if self.field is not None and self.scan_mode and stamp_s - self.last_scan >= self.scan_period:
            self.last_scan = stamp_s
            if self.scan_nav_layer:
                self.update_nav_field(stamp_s)
            reg = self.scan_match(depth, t_map_cam, base, stamp)
        self.last_base_xy = base[:2, 3].copy()
        self.update_from_seen(depth, t_map_cam, stamp_s)
        if self.depth_dump and self.mapper.locked is not None and stamp_s - self.last_dump >= self.depth_dump_period:
            self.last_dump = stamp_s
            self.dump_items.append((stamp_s, record_depth(depth), t_map_cam))
            if time.monotonic() - self.last_dump_write > 60.0:
                self.write_depth_dump()
        if self.frozen:
            return
        # 凍結（鎖住建圖圈的格子）之後，只在位姿最近被確認過時才寫地圖（scan_match 2）：b40_s33 探索時 VIO 漂了 0.3–0.7 m、
        # 100 多秒沒有接受任何修正，用漂掉的位姿把障礙物畫在車子真正站的地方，之後被鎖住、車子再也規劃不出去（更新紀錄 046）
        if self.scan_mode == 2 and self.mapper.locked is not None and self.map_write != "verified":
            self.write_registered(depth, t_map_cam, base, reg, stamp_s)
            return
        verified = stamp_s - self.verified_t <= self.verify_window_s
        if self.scan_mode == 2 and self.mapper.locked is not None and not verified and not self.filling():
            self.stats["unverified"] += 1
            return
        t1 = time.monotonic()
        self.mapper.integrate(depth, self.intrinsics, t_map_cam)
        self.stats["integrated"] += 1
        self.stats["integrate_s"] += time.monotonic() - t1
        # 位姿確認過時，車子站的地方一定可通行：連鎖住的格子也清掉（先前畫錯的障礙物）
        self.mapper.mark_free_disk((base[0, 3], base[1, 3]), self.robot_radius,
                                   override_locked=self.scan_mode == 2 and verified)
        if self.recording and len(self.record) < self.record_max:
            xy = base[:2, 3].copy()
            dist = self.record[-1][3] + float(np.linalg.norm(xy - self.record[-1][2])) if self.record else 0.0
            self.record.append((record_depth(depth), t_map_cam, xy, dist, stamp_s))
        self.history.maybe_snapshot(self.mapper, stamp_s, len(self.record))

    def update_from_seen(self, depth: np.ndarray, t_map_cam: np.ndarray, stamp_s: float) -> None:
        if (self.seen is None or not self.anchored or (self.map_load and not self.anchored_once)
                or self.mapper.locked is None or (self.seen_window_s > 0 and stamp_s - self.verified_t > self.seen_window_s)):
            return
        if self.seen_pose is not None and stamp_s - self.seen_t < 1.0:   # 停著時同一個畫面最多每秒算一次
            d = float(np.linalg.norm(t_map_cam[:2, 3] - self.seen_pose[:2, 3]))
            turn = abs(math.remainder(yaw_of(t_map_cam[:3, :3]) - yaw_of(self.seen_pose[:3, :3]), 2 * math.pi))
            if d < 0.05 and turn < math.radians(10):
                return
        self.seen_pose, self.seen_t = t_map_cam, stamp_s
        self.seen.integrate(depth, self.intrinsics, t_map_cam)
        added, removed = self.mapper.apply_seen(self.seen.logodds, self.seen_occupied, self.seen_free)
        if added or removed:
            self.seen_added += added
            self.seen_removed += removed
            self.get_logger().info(f"地圖即時更新：新增障礙 {added} 格、清掉 {removed} 格（累計 {self.seen_added} / {self.seen_removed}）")

    def filling(self) -> bool:
        """載入地圖、開機定位過、目前有錨定：未知格子不等位姿確認就寫（鎖住的已知格不會被改）。"""
        return bool(self.map_load) and self.fill_unknown and self.anchored and self.anchored_once

    def write_registered(self, depth: np.ndarray, t_map_cam: np.ndarray, base: np.ndarray, reg, stamp_s: float) -> None:
        """map_write registered / registered_orb：比對完整通過就用修正後的位姿寫，否則（registered_orb）最近有小修正才用估計位姿寫。"""
        if reg is not None and (np.linalg.norm(reg[:2, 3] + reg[:2, :2] @ base[:2, 3] - base[:2, 3]) > self.write_reg_max_m
                                or abs(math.degrees(yaw_of(reg[:3, :3]))) > self.write_reg_max_deg):
            reg = None
        if reg is not None:
            self.last_reg = (stamp_s, reg)
        elif stamp_s - self.last_reg[0] <= self.write_hold:
            reg = self.last_reg[1]
        if reg is not None:
            t_cam, t_base = reg @ t_map_cam, reg @ base
        elif self.map_write == "registered_orb" and stamp_s - self.small_corr_t <= 2.0:
            t_cam, t_base = t_map_cam, base
        elif self.map_write == "registered_verified" and stamp_s - self.verified_t <= self.verify_window_s:
            t_cam, t_base = t_map_cam, base
        elif self.filling():   # 148：實車走這條（map_write registered_verified）。只進 /map，比對參考（reg_mapper）不收
            t_cam, t_base = t_map_cam, base
        else:
            self.stats["unverified"] += 1
            return
        if self.last_write is not None:
            d = float(np.linalg.norm(t_cam[:2, 3] - self.last_write[:2, 3]))
            turn = abs(math.remainder(yaw_of(t_cam[:3, :3]) - yaw_of(self.last_write[:3, :3]), 2 * math.pi))
            if d < self.write_min_move and turn < self.write_min_turn:
                self.stats["still"] += 1
                return
        self.last_write = t_cam
        t1 = time.monotonic()
        self.mapper.integrate(depth, self.intrinsics, t_cam)
        self.stats["integrated"] += 1
        self.stats["integrate_s"] += time.monotonic() - t1
        self.mapper.mark_free_disk((t_base[0, 3], t_base[1, 3]), self.robot_radius, override_locked=reg is not None)
        if reg is not None:
            self.reg_mapper.integrate(depth, self.intrinsics, t_cam)
        self.history.maybe_snapshot(self.mapper, stamp_s, len(self.record))

    def update_nav_field(self, stamp_s: float) -> None:
        """scan_nav_layer：每秒存一份地圖快照，用 nav_layer_delay_s 秒前那份重建比對參考（建圖圈 + 導航中記住的格子）。"""
        if self.lap_occ is None or stamp_s - self.nav_field_t < 1.0:
            return
        self.nav_field_t = stamp_s
        self.nav_snaps.append((stamp_s, self.reg_mapper.logodds.copy()))
        old = [sn for sn in self.nav_snaps if sn[0] <= stamp_s - self.nav_layer_delay]
        if not old:
            return
        self.nav_snaps = self.nav_snaps[len(old) - 1:]
        snap = old[-1][1]
        nav_occ = (snap >= self.nav_layer_thr) & ~self.lap_known
        known = self.lap_known | nav_occ | (snap <= self.mapper.params.free_threshold)
        self.field = LikelihoodField(self.lap_occ | nav_occ, self.spec, self.scan_params.sigma, known)

    def write_depth_dump(self) -> None:
        self.last_dump_write = time.monotonic()
        if not self.dump_items or self.intrinsics is None:
            return
        np.savez_compressed(self.depth_dump, stamps=np.array([d[0] for d in self.dump_items]),
                            depth=np.stack([d[1] for d in self.dump_items]), t_map_cam=np.stack([d[2] for d in self.dump_items]),
                            intrinsics=np.array(record_intrinsics(self.intrinsics)))

    def lap_reference(self, stamp_s: float):
        """建圖圈中比對用的參考：至少 3 s 前的地圖快照（不和剛畫的格子比，否則永遠是 0 修正），每 5 s 換一次。"""
        if self.lap_ref is not None and stamp_s - self.lap_ref_t < 5.0:
            return self.lap_ref
        snap = next((sn for sn in reversed(self.history.snapshots) if sn.stamp <= stamp_s - 3.0), None)
        if snap is None or snap.frames < 30:
            return None
        p = self.mapper.params
        occ = snap.logodds >= p.occupied_threshold
        self.lap_ref = LikelihoodField(occ, self.spec, self.scan_params.sigma, occ | (snap.logodds <= p.free_threshold))
        self.lap_ref_t = stamp_s
        return self.lap_ref

    def scan_match(self, depth: np.ndarray, t_map_cam: np.ndarray, base: np.ndarray, stamp: Time, field=None):
        """和建圖圈地圖（field 沒給時）比對一次；連續 scan_agree_n 次一致時發布修正（scan_mode 2）或只記錄（1）。
        回傳這次完整通過（不含部分通過）時的 4×4 修正（map_write registered 用），否則 None。"""
        field = self.field if field is None else field
        t0 = time.monotonic()
        stamp_s = stamp.nanoseconds * 1e-9
        pts = scan_points(depth, self.intrinsics, t_map_cam, self.scan_params)
        here = base[:2, 3]
        # 點數門檻在 scan_ok 判斷；15 點以上都比對並記錄，離線分析才看得到各種門檻的效果（相機低、地板佔大半，
        # 2D 去重複後一張常只有 30–70 點：b39_s11 用 60 點門檻時大部分深度根本沒比對）
        pts = field.observed(pts)
        r = match(field, pts, here, self.scan_params) if len(pts) >= 15 else None
        st = self.scan_stats
        st["tried"] += 1
        st["ms"] += 1e3 * (time.monotonic() - t0)
        ok = scan_ok(r, self.scan_min_points, self.scan_min_inliers, self.scan_min_drop)
        partial = False
        if (not ok and self.scan_partial and r is not None and r.points >= self.scan_min_points
                and r.inliers >= self.scan_min_inliers and r.score > r.score_zero):
            # 只有一個軸平坦（只看到一面牆）：用垂直那個軸的分量（mapping/scan_match.observable_correction）
            obs = observable_correction(r, self.scan_min_drop)
            if obs is not None:
                r = dataclasses.replace(r, dx=obs[0], dy=obs[1], dyaw=obs[2])
                ok = partial = True
        yaw = yaw_of(base[:3, :3])
        if r is not None:
            # 分析用：每次比對都記錄（離線和真值比較，scan_match 1 時用來決定門檻）
            self.get_logger().info(
                f"掃描比對 t={stamp_s:.2f} 位置 ({here[0]:+.3f}, {here[1]:+.3f}, {yaw:+.4f}) "
                f"修正 ({r.dx:+.3f}, {r.dy:+.3f}, {math.degrees(r.dyaw):+.2f}°) 分數 {r.score:.3f}/{r.score_zero:.3f} "
                f"內點 {r.inliers}/{r.points} 尖度 {r.min_drop:.3f}/{r.perp_drop:.3f} "
                f"{'部分通過' if partial else ('通過' if ok else '不通過')}")
        if not ok:
            return None
        st["ok"] += 1
        reg = None if partial else correction_matrix(r, here)
        if r.shift <= self.verify_scan_m and abs(math.degrees(r.dyaw)) <= self.verify_scan_deg:
            self.verified_t = stamp_s   # 深度和地圖對得上、幾乎不用修：位姿可信
        try:
            t_mo = transform_to_matrix(self.tf_buffer.lookup_transform(self.map_frame, "odom", stamp))
            t_mo_now = transform_to_matrix(self.tf_buffer.lookup_transform(self.map_frame, "odom", Time()))
        except TransformException:
            return reg
        self.scan_targets = [(s, t) for s, t in self.scan_targets if stamp_s - s <= self.scan_agree_s]
        self.scan_targets.append((stamp_s, correction_matrix(r, here) @ t_mo))
        if len(self.scan_targets) < self.scan_agree_n:
            return reg
        here_now = (t_mo_now @ np.linalg.inv(t_mo) @ np.array([here[0], here[1], 0.0, 1.0]))[:2]
        agreed = agreed_correction([t for _, t in self.scan_targets[-self.scan_agree_n:]], t_mo_now, here_now,
                                   self.scan_agree_m, self.scan_agree_deg)
        if agreed is None:
            return reg
        shift_xy, dyaw = agreed
        self.scan_targets = []
        if np.linalg.norm(shift_xy) < self.scan_min_apply_m and abs(math.degrees(dyaw)) < self.scan_min_apply_deg:
            return reg
        if np.linalg.norm(shift_xy) > self.scan_max_apply_m or abs(math.degrees(dyaw)) > self.scan_max_apply_deg:
            self.get_logger().warn(f"掃描比對修正太大不發布：位移 ({shift_xy[0]:+.3f}, {shift_xy[1]:+.3f})、{math.degrees(dyaw):+.2f}°")
            return reg
        c = math.cos(dyaw), math.sin(dyaw)
        rot = np.array([[c[0], -c[1]], [c[1], c[0]]])
        tx, ty = here_now + shift_xy - rot @ here_now
        self.get_logger().info(f"掃描比對修正{'' if self.scan_mode == 2 else '（只記錄）'}：位移 ({shift_xy[0]:+.3f}, "
                               f"{shift_xy[1]:+.3f})、{math.degrees(dyaw):+.2f}°，位置 ({here_now[0]:+.2f}, {here_now[1]:+.2f})")
        if self.scan_mode != 2:
            return reg
        msg = PoseStamped()
        msg.header.stamp, msg.header.frame_id = stamp.to_msg(), self.map_frame
        msg.pose.position.x, msg.pose.position.y = float(tx), float(ty)
        q = matrix_to_quat(np.array([[c[0], -c[1], 0.0], [c[1], c[0], 0.0], [0.0, 0.0, 1.0]]))
        msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w = q
        self.corr_pub.publish(msg)
        st["published"] += 1
        return reg

    def on_correction(self, msg: PoseStamped) -> None:
        """/reloc/correction（ORB 或掃描比對）：在車子位置的修正量很小，表示修正前的位姿就是對的。"""
        self.last_reg = (-math.inf, None)   # map → odom 改了：沿用的比對修正不再適用
        if self.last_base_xy is None:
            return
        q, p = msg.pose.orientation, msg.pose.position
        c = se3(quat_to_matrix(q), (p.x, p.y, 0.0))
        here = np.array([self.last_base_xy[0], self.last_base_xy[1], 0.0, 1.0])
        if float(np.linalg.norm((c @ here)[:2] - here[:2])) <= self.verify_corr_m:
            self.verified_t = self.small_corr_t = Time.from_msg(msg.header.stamp).nanoseconds * 1e-9

    def on_vio_reset(self, _msg: Empty) -> None:
        """VIO 失效：地圖回滾到 rollback_s 秒之前（失效前幾秒的位姿已經在發散）。"""
        self.latest_depth = None
        self.scan_targets = []   # 重啟前的 map → odom 和之後的無關
        self.verified_t = -math.inf
        if self.seen is not None:
            self.seen.logodds[:] = 0.0   # 失效前幾秒的位姿已經在發散
        self.lap_ref = None      # 回滾後快照變了
        self.nav_snaps, self.last_write, self.last_reg = [], None, (-math.inf, None)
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
                               f"未整合就被取代 {st['replaced']}、等錨點生效 {st['settle']}、位姿未確認不寫 {st['unverified']}、靜止略過 {st['still']}；整合平均 {1e3 * st['integrate_s'] / n:.0f} ms、"
                               f"查 TF 共 {st['tf_wait_s']:.2f} s")
        self.stats = {k: 0 if isinstance(v, int) else 0.0 for k, v in st.items()}
        sc = self.scan_stats
        if sc["tried"]:
            self.get_logger().info(f"20 s 掃描比對：{sc['tried']} 次、通過 {sc['ok']}、發布修正 {sc['published']}，"
                                   f"平均 {sc['ms'] / sc['tried']:.0f} ms")
            self.scan_stats = {k: 0 if isinstance(v, int) else 0.0 for k, v in sc.items()}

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

    def load_map_package(self, path: str) -> None:
        z = np.load(path)
        spec = (float(z["resolution"]), tuple(float(v) for v in z["origin_xy"]), tuple(int(v) for v in z["size_xy"]))
        here = (self.spec.resolution, tuple(float(v) for v in self.spec.origin_xy), tuple(int(v) for v in self.spec.size_xy))
        if spec != here:
            raise RuntimeError(f"地圖包 {path} 的格子設定 {spec} 和這次的 {here} 不同（MAP_SIZE_M 要一樣）")
        self.mapper.logodds = z["logodds"].astype(np.float32)
        self.mapper.frames = int(z["frames"])
        self.record, self.recording = [], False
        self.anchored = False   # 開機定位（vio_guard start_unanchored）錨定前位姿是假的，不整合
        # 140：載入的地圖當第一份快照。沒有它時，還沒整合任何深度就 VIO 失效會回滾成空白（張數歸零，
        # 這時另存的補掃地圖 frames=0，下次載入不會發布 /map）
        self.history.maybe_snapshot(self.mapper, -math.inf, 0)
        self.get_logger().info(f"載入地圖包 {path}（{self.mapper.frames} 張深度建成），直接凍結")
        self.on_freeze(SetBool.Request(data=True), SetBool.Response())

    def save_map_package(self, path: str) -> None:
        np.savez(path, logodds=self.mapper.logodds, frames=self.mapper.frames, resolution=self.spec.resolution,
                 origin_xy=np.array(self.spec.origin_xy, float), size_xy=np.array(self.spec.size_xy, int))
        self.get_logger().info(f"地圖包：地圖存到 {path}")

    def on_freeze(self, request, response):
        response.success = True
        target = self.scan_save if self.map_load else self.map_save
        if request.data and target:
            self.save_map_package(target)
        if request.data and self.scan_mode:
            # 掃描比對的參考：只用建圖圈的 occupied 格（導航中補畫的格子不算，見檔頭）
            p = self.mapper.params
            occ = self.mapper.logodds >= p.occupied_threshold
            self.lap_occ, self.lap_known = occ, occ | (self.mapper.logodds <= p.free_threshold)
            self.field = LikelihoodField(occ, self.spec, self.scan_params.sigma, self.lap_known)
            self.get_logger().info(f"掃描比對參考地圖：建圖圈 occupied {int(occ.sum())} 格")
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
        if self.lap_dump:
            # 不壓縮：2318 張壓縮要 2.7 s（算在按 Enter 後的等待裡），不壓縮 0.09 s、檔案 46 → 89 MB（更新紀錄 082）
            np.savez(self.lap_dump, depth=np.stack([r[0] for r in self.record]),
                     t_map_cam=np.stack([r[1] for r in self.record]), xy=np.stack([r[2] for r in self.record]),
                     dist=np.array([r[3] for r in self.record]), stamps=np.array([r[4] for r in self.record]),
                     intrinsics=np.array(self.intrinsics), loop=np.array(json.dumps(d)))
        rebuilt = OccupancyMapper(self.spec, self.mapper.params)
        if "keyframes" in d:
            # 位姿圖（relocalizer 的 loop_posegraph）：各關鍵幀的修正依時間內插到每張深度（更新紀錄 050）
            nodes = np.array(d["keyframes"], float)
            nodes = nodes[np.argsort(nodes[:, 0])]
            correction = lambda _dist, stamp: correction_matrix2(interpolate_corrections(nodes[:, 0], nodes[:, 1:], stamp))
        else:
            correction = lambda dist, _stamp: partial_loop_correction(d["center"], d["shift_xy"], d["yaw"],
                                                                      min(dist / total, 1.0))
        replay_records(rebuilt, self.record, self.intrinsics, self.robot_radius, correction)
        clear_driven_path(rebuilt, self.record, self.path_clear_radius, correction)
        self.mapper.logodds, self.mapper.frames = rebuilt.logodds, rebuilt.frames
        self.history.clear()   # 修正前的快照不能再用來回滾
        self.lap_ref = None
        self.get_logger().info(f"迴環修正：用 {len(self.record)} 張深度重建地圖（{'位姿圖' if 'keyframes' in d else '線性分攤'}，"
                               f"{time.monotonic() - t0:.1f} s）")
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
        if node.depth_dump:
            node.write_depth_dump()
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
