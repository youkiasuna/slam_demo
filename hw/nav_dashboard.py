"""導航儀表板（更新紀錄 101）：給 hw/teleop_web.py 用，把地圖、車子位姿、規劃路線、流程階段和 VIO 狀態轉給網頁，
並把網頁上點的目標、流程按鈕轉成 ROS 訊息。

訂閱：
  /map（OccupancyGrid，transient local）→ 灰階 PNG（-1 = 未知 205、0 = 空地 255、100 = 障礙 0；第一列是 y 最大），改了才重送
  TF map → base_link → 車子位姿；/plan（Path）→ 路線（取樣到最多 200 點）
  /vio_guard/state（String，latched）→ ok / recovering 等；/app/phase（String，latched，tools/app_phase.py 發）→ 流程階段
發布：
  /sim/goal_arrow（PoseStamped，map）：網頁點的目標；nav/goal_marker.py 接手（VIO 恢復中先記著、落在障礙時移到附近空地、記錄結果）。
    朝向 = 從車子目前位置指向目標（097 起實車不要求終點朝向）
  /app/command（String）：流程按鈕，例如 finish_lap（建圖圈結束，等同 run_real 的 Enter）
"""
from __future__ import annotations

import math

import numpy as np

PHASE_NAMES = {
    "starting": "啟動中",
    "mapping": "建圖圈：遙控繞一圈，回到出發點後按「建圖圈完成」",
    "loop_closing": "迴環修正、重建地圖中",
    "nav_starting": "啟動導航中（約 1 分鐘）",
    "boot_localizing": "載入地圖包：遙控慢慢開，等開機定位",
    "exploring": "自動補掃：車子會自己開（按停車或推搖桿結束補掃）",
    "review": "確認地圖：看下面的地圖，需要就「自動補掃」，沒問題按「完成地圖」",
    "navigating": "導航：在地圖上點目標",
    "navigating_loaded": "導航：在地圖上點目標；地圖有缺可按「自動補掃」",
}
COMMANDS = {"finish_lap", "explore", "stop_explore", "confirm_map", "drop_goal"}


def grid_to_gray(data, width: int, height: int) -> np.ndarray:
    """OccupancyGrid.data → 灰階影像（上下翻轉，第一列是 y 最大）。"""
    g = np.asarray(data, dtype=np.int16).reshape(height, width)
    img = np.full(g.shape, 205, np.uint8)
    known = g >= 0
    img[known] = (255 - np.clip(g[known], 0, 100) * 255 // 100).astype(np.uint8)
    return img[::-1].copy()


def costmap_to_bgra(data, width: int, height: int) -> np.ndarray:
    """Nav2 costmap → 疊在地圖上的半透明影像（BGRA，上下翻轉同 grid_to_gray）：
    253–254（車子中心進去就會撞：障礙物本身與內切半徑）紅色；1–252（膨脹區，越近障礙越不透明）橘色；0 與 255（未知）透明。"""
    g = np.asarray(data, dtype=np.int16).reshape(height, width)
    g = np.where(g < 0, 255, g)   # OccupancyGrid 的 −1（未知）
    img = np.zeros((height, width, 4), np.uint8)
    lethal = (g >= 253) & (g <= 254)
    inflated = (g >= 1) & (g <= 252)
    img[lethal] = (40, 40, 220, 150)
    img[inflated, :3] = (0, 140, 255)
    img[inflated, 3] = (20 + g[inflated] * 90 // 252).astype(np.uint8)
    return img[::-1].copy()


def goal_yaw(robot_xy: tuple[float, float] | None, goal_xy: tuple[float, float]) -> float:
    """目標朝向：從車子指向目標；不知道車子在哪時 0。"""
    if robot_xy is None:
        return 0.0
    dx, dy = goal_xy[0] - robot_xy[0], goal_xy[1] - robot_xy[1]
    return math.atan2(dy, dx) if math.hypot(dx, dy) > 1e-3 else 0.0


GOAL_STATUS = {1: "已接受", 2: "前往中", 3: "取消中", 4: "已到達", 5: "已取消", 6: "失敗（Nav2 中止）"}
GOAL_PHASES = (None, "navigating", "navigating_loaded")   # 這些流程階段才收目標（None：沒有流程狀態，例如模擬）


def goal_allowed(phase: str | None) -> bool:
    return phase in GOAL_PHASES


FOOTPRINT_HALF = (0.21, 0.16)   # 車身（含輪子）半長、半寬 m，同 nav2_params.yaml 的 footprint
MONITOR_ACTIONS = {0: "正常", 1: "停車（前方太近）", 2: "減速", 3: "接近障礙物，減速", 4: "限速"}


def footprint_clearance(grid_data, width: int, height: int, resolution: float, origin_xy, base_pose,
                        half=FOOTPRINT_HALF) -> float | None:
    """local costmap 的致命格（100）到車身矩形邊緣的最短距離 m（車身內為負）；沒有致命格時 None。
    base_pose = (x, y, yaw)：車子在 costmap 座標（odom）的位姿。"""
    g = np.asarray(grid_data, dtype=np.int16).reshape(height, width)
    rows, cols = np.nonzero(g == 100)
    if len(rows) == 0:
        return None
    px = origin_xy[0] + (cols + 0.5) * resolution - base_pose[0]
    py = origin_xy[1] + (rows + 0.5) * resolution - base_pose[1]
    c, s = math.cos(base_pose[2]), math.sin(base_pose[2])
    bx, by = np.abs(px * c + py * s) - half[0], np.abs(-px * s + py * c) - half[1]
    d = np.hypot(np.maximum(bx, 0), np.maximum(by, 0)) + np.minimum(np.maximum(bx, by), 0)
    return float(d.min())


def start_offset(pose, start) -> tuple[float, float] | None:
    """離出發點多遠（m）、朝向差幾度；任一個不知道時 None。"""
    if pose is None or start is None:
        return None
    dyaw = math.degrees(abs(math.remainder(pose[2] - start[2], 2 * math.pi)))
    return math.dist(pose[:2], start[:2]), dyaw


LAPS_TARGET = 2   # 建議建圖圈數：111 模擬一圈 9/12、兩圈 12/12（第二圈的迴環邊跨過失效處的斷點）
# 圈數用 relocalizer 的 /reloc/laps（影像對到出發點附近的關鍵幀）；用位置判斷不行：迴環修正前 VIO 漂 0.6–1.5 m（112）


def path_length(points: list) -> float:
    return float(sum(math.dist(points[k], points[k + 1]) for k in range(len(points) - 1)))


def downsample(points: list, limit: int = 200) -> list:
    if len(points) <= limit:
        return points
    idx = np.linspace(0, len(points) - 1, limit).round().astype(int)
    return [points[i] for i in idx]


class NavDashboard:
    def __init__(self, node, goal_topic: str = "/sim/goal_arrow"):
        from geometry_msgs.msg import PoseStamped
        from nav_msgs.msg import OccupancyGrid, Path
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from std_msgs.msg import Int32, String
        from tf2_ros import Buffer, TransformListener
        self.node, self.PoseStamped, self.String = node, PoseStamped, String
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.grid = None            # 最新的 /map（rclpy 執行緒寫入）
        self.grid_seq = 0
        self.plan: list = []
        self.guard = None
        self.phase = None
        self.last_goal = None
        node.create_subscription(OccupancyGrid, "/map", self.on_map, latched)
        node.create_subscription(Path, "/plan", self.on_plan, 1)
        node.create_subscription(String, "/vio_guard/state", lambda m: setattr(self, "guard", m.data), latched)
        node.create_subscription(String, "/app/phase", lambda m: setattr(self, "phase", m.data), latched)
        self.laps = None            # relocalizer 的 /reloc/laps（latched）；沒收到時網頁不顯示圈數
        node.create_subscription(Int32, "/reloc/laps", lambda m: setattr(self, "laps", m.data), latched)
        self.start = None           # 建圖圈的出發點 (x, y, yaw)：slam_tf_bridge 的 /slam/start_pose；沒有時用進入 mapping 後第一個位姿
        node.create_subscription(PoseStamped, "/slam/start_pose", self.on_start_pose, latched)
        self.costmap, self.costmap_seq = None, 0   # /global_costmap/costmap（map 座標）
        node.create_subscription(OccupancyGrid, "/global_costmap/costmap", self.on_costmap, latched)
        self.local = None           # /local_costmap/costmap（odom 座標）
        self.monitor = None         # /collision_monitor_state 的 action_type
        node.create_subscription(OccupancyGrid, "/local_costmap/costmap", lambda m: setattr(self, "local", m), 1)
        try:
            from nav2_msgs.msg import CollisionMonitorState
            node.create_subscription(CollisionMonitorState, "/collision_monitor_state",
                                     lambda m: setattr(self, "monitor", int(m.action_type)), 10)
        except ImportError:   # 沒有 nav2_msgs（只裝遙控的環境）
            pass
        from action_msgs.msg import GoalStatusArray
        self.goal_status = None     # Nav2 最新一個目標的狀態碼（GOAL_STATUS）
        node.create_subscription(GoalStatusArray, "/navigate_to_pose/_action/status", self.on_goal_status, latched)
        self.goal_pub = node.create_publisher(PoseStamped, goal_topic, 10)
        self.cmd_pub = node.create_publisher(String, "/app/command", 10)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, node)

    def on_map(self, msg) -> None:
        self.grid, self.grid_seq = msg, self.grid_seq + 1

    def on_start_pose(self, msg) -> None:
        q = msg.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.start = (round(msg.pose.position.x, 3), round(msg.pose.position.y, 3), round(yaw, 3))
        self.node.get_logger().info(f"建圖圈出發點（slam_tf_bridge）：({self.start[0]:.2f}, {self.start[1]:.2f}, {math.degrees(yaw):.0f}°)")

    def on_costmap(self, msg) -> None:
        self.costmap, self.costmap_seq = msg, self.costmap_seq + 1

    def costmap_message(self) -> tuple[int, dict] | None:
        """(序號, 網頁訊息)：global costmap 的半透明 PNG；沒有時 None。"""
        import base64

        import cv2
        msg, seq = self.costmap, self.costmap_seq
        if msg is None:
            return None
        info = msg.info
        ok, png = cv2.imencode(".png", costmap_to_bgra(msg.data, info.width, info.height))
        if not ok:
            return None
        return seq, {"type": "costmap", "png": base64.b64encode(png.tobytes()).decode(), "resolution": info.resolution,
                     "origin": [info.origin.position.x, info.origin.position.y], "width": info.width, "height": info.height}

    def on_goal_status(self, msg) -> None:
        if msg.status_list:
            latest = max(msg.status_list, key=lambda st: (st.goal_info.stamp.sec, st.goal_info.stamp.nanosec))
            self.goal_status = int(latest.status)

    def on_plan(self, msg) -> None:
        self.plan = downsample([(round(p.pose.position.x, 3), round(p.pose.position.y, 3)) for p in msg.poses])

    def pose(self) -> tuple[float, float, float] | None:
        from rclpy.time import Time
        try:
            tf = self.tf_buffer.lookup_transform("map", "base_link", Time())
        except Exception:   # 還沒有 TF（啟動中、建圖圈開始前）
            return None
        t, q = tf.transform.translation, tf.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        return round(t.x, 3), round(t.y, 3), round(yaw, 3)

    def clearance(self) -> float | None:
        """車身邊緣到 local costmap 最近障礙格的距離 m；沒有 costmap / TF / 障礙格時 None。"""
        from rclpy.time import Time
        cm = self.local
        if cm is None:
            return None
        try:
            tf = self.tf_buffer.lookup_transform(cm.header.frame_id or "odom", "base_link", Time())
        except Exception:
            return None
        t, q = tf.transform.translation, tf.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        return footprint_clearance(cm.data, cm.info.width, cm.info.height, cm.info.resolution,
                                   (cm.info.origin.position.x, cm.info.origin.position.y), (t.x, t.y, yaw))

    def map_message(self) -> tuple[int, dict] | None:
        """(序號, 網頁訊息)：地圖 PNG（base64）與座標資訊；沒有地圖時 None。"""
        import base64

        import cv2
        msg, seq = self.grid, self.grid_seq
        if msg is None:
            return None
        info = msg.info
        ok, png = cv2.imencode(".png", grid_to_gray(msg.data, info.width, info.height))
        if not ok:
            return None
        return seq, {"type": "map", "png": base64.b64encode(png.tobytes()).decode(), "resolution": info.resolution,
                     "origin": [info.origin.position.x, info.origin.position.y], "width": info.width, "height": info.height}

    def status_message(self) -> dict:
        pose = self.pose()
        if self.start is None and self.phase == "mapping" and pose is not None:
            self.start = pose
            self.node.get_logger().info(f"記下建圖圈出發點 ({pose[0]:.2f}, {pose[1]:.2f}, {math.degrees(pose[2]):.0f}°)")
        off = start_offset(pose, self.start)
        return {"laps": self.laps, "laps_target": LAPS_TARGET,"type": "nav", "pose": pose, "plan": self.plan, "start": self.start,
                "start_dist_m": None if off is None else round(off[0], 2), "start_dyaw_deg": None if off is None else round(off[1]), "guard": self.guard, "phase": self.phase,
                "phase_text": PHASE_NAMES.get(self.phase, self.phase), "goal": self.last_goal,
                "goal_allowed": goal_allowed(self.phase), "goal_status": GOAL_STATUS.get(self.goal_status),
                "remaining_m": round(path_length(self.plan), 2) if self.plan and self.goal_status in (1, 2) else None,
                "clearance_m": None if (c := self.clearance()) is None else round(c, 2),
                "monitor": MONITOR_ACTIONS.get(self.monitor), "monitor_code": self.monitor}

    def send_goal(self, x: float, y: float) -> str:
        if not goal_allowed(self.phase):
            # 導航階段之前沒有程式收目標（模擬 goal_marker、實車 run_real 都在導航階段才開），送了也會不見（websim 12-09）
            return f"現在是「{PHASE_NAMES.get(self.phase, self.phase)}」，進入導航階段後才能送目標"
        p = self.pose()
        yaw = goal_yaw(p[:2] if p else None, (x, y))
        msg = self.PoseStamped()
        msg.header.frame_id = "map"
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.pose.position.x, msg.pose.position.y = float(x), float(y)
        msg.pose.orientation.z, msg.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.goal_pub.publish(msg)
        self.last_goal = (round(x, 3), round(y, 3))
        self.node.get_logger().info(f"網頁目標：({x:.2f}, {y:.2f})")
        return f"已送出目標 ({x:.2f}, {y:.2f})"

    def command(self, cmd: str) -> str:
        if cmd not in COMMANDS:
            return f"不認得的指令：{cmd}"
        self.cmd_pub.publish(self.String(data=cmd))
        self.node.get_logger().info(f"網頁流程指令：{cmd}")
        return {"finish_lap": "已送出「建圖圈完成」", "explore": "開始自動補掃", "stop_explore": "停止補掃",
                "confirm_map": "完成地圖，存檔中", "drop_goal": ""}[cmd]
