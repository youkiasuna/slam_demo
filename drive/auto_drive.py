"""自動駕駛節點（更新紀錄 073）：手機畫面 → 行為模仿模型（左 / 直 / 右）+ 單目深度安全層 → /cmd_vel。

決策在 drive/autopilot.py（離線重播 drive/auto_replay.py 用同一份）。這個節點只管什麼時候可以發布：
  - 預設不開：要收到 /auto_drive/enable（std_msgs/Bool）true 才開；遙控網頁（hw/teleop_web.py）按「開始自動駕駛」後每 50 ms 送一次，
    enable_timeout_s 內沒收到（網頁關掉、斷線、手機鎖螢幕）就停
  - 一次最多開 max_run_s 秒，時間到停車；要先關掉再開才會重新計時
  - 畫面超過 stale_s（1 s）沒更新（手機斷線、自動鎖定）就送 0；畫面晚到時（用拍攝時間算）只在上一張看到的前方空間內往前（autopilot.coast）
    074：實車手機畫面開車時一陣一陣送到，平均晚 0.27 s、最多 0.67 s；原本 0.5 s 就停車，開起來一頓一頓
  - 沒啟用時不發布 /cmd_vel（遙控網頁可以直接開）；停下來那一刻送一次 0（ESP32 橋接 0.5 s 沒收到指令也會自己停）
沒啟用時模型照樣跑，/auto_drive/status 照樣發布，遙控網頁可以先看模型的判斷和前方距離再決定要不要開。

發布：/cmd_vel（Twist，cmd_topic 參數）、/auto_drive/status（String，JSON：狀態、剩餘秒數、模型機率、指令、前方距離、推論時間）
在 pixi depth 環境執行（同時有 ROS 與 PyTorch，要 GPU）：
  pixi run -e depth env ROS_DOMAIN_ID=70 python drive/auto_drive.py --ros-args -p v_fwd:=0.15 -p max_run_s:=30.0
沒有遙控網頁時也可以用指令開（Ctrl+C 停掉這個指令，0.5 s 後車子就停）：
  ros2 topic pub -r 10 /auto_drive/enable std_msgs/msg/Bool "{data: true}"
"""

from __future__ import annotations

import json
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drive.frontier import best_direction, wrap
from drive.explore_plan import Explorer
from drive.wall_follow import LapDetector, WallConfig, WallFollower, map_distances
from drive.autopilot import PilotConfig, RunGate, SpinPulser, coast, load_pilot  # noqa: E402


def resolve(path: str) -> Path | None:
    if not path:
        return None
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


class AutoDrive(Node):
    def __init__(self) -> None:
        super().__init__("auto_drive")
        p = self.declare_parameter
        p("policy_ckpt", "outputs/policy/bc_v2/best.pt")
        p("depth_ckpt", "outputs/distill/student_real/best.pt")   # 空字串：不用深度安全層（不建議）
        p("car", "hw/car.yaml")
        p("image_topic", "/camera/image_raw")
        p("cmd_topic", "/cmd_vel")
        defaults = PilotConfig()
        for k in ("v_fwd", "turn_w", "turn_v", "ema_s", "margin", "stop_m", "release_m"):
            p(k, float(getattr(defaults, k)))
        p("side_near_m", 0.45)   # 142：實車前方空但左側一路靠近到 0.24 m 仍直走而撞到；0.45 是起始值，沒有量測依據
        p("explore_unknown", True)   # 146：有 /map 和 map → base_link 時（建圖圈），前方空就往未知區域偏
        p("approach_m", 0.6)   # 實車第一次（074）模型離障礙很遠就一直原地轉；0 = 完全照模型
        p("spin_on_s", 0.3)    # 原地轉「轉 0.3 s、停 0.4 s」（074：畫面晚到讓連續轉多轉 20–40°）；spin_off_s 0 = 連續轉
        p("spin_off_s", 0.4)
        p("max_run_s", 30.0)
        p("enable_timeout_s", 0.5)
        p("stale_s", 1.0)
        p("rate_hz", 20.0)
        p("torch_threads", 2)
        g = lambda name: self.get_parameter(name).value
        cfg = PilotConfig(**{k: float(g(k)) for k in ("v_fwd", "turn_w", "turn_v", "ema_s", "margin", "stop_m", "release_m", "approach_m", "side_near_m")})
        import cv2
        import torch
        cv2.setNumThreads(1)
        torch.set_num_threads(int(g("torch_threads")))   # 預設用滿所有核心，會和其他節點搶 CPU
        torch.set_num_interop_threads(1)
        self.get_logger().info(f"載入模型：{g('policy_ckpt')}、深度 {g('depth_ckpt') or '（不用）'}…")
        self.pilot = load_pilot(resolve(g("policy_ckpt")), resolve(g("depth_ckpt")), resolve(g("car")), cfg)
        self.gate = RunGate(float(g("enable_timeout_s")), float(g("max_run_s")), float(g("stale_s")))
        self.cmd = (0.0, 0.0)
        self.decision = None
        self.frame_stamp: float | None = None   # 做這個決策的畫面的拍攝時間（主機時鐘，phone_bridge 對過時）
        self.stop_m = cfg.stop_m
        self.pulser = SpinPulser(float(g("spin_on_s")), float(g("spin_off_s")))
        self.latest = None
        self.lock = threading.Lock()
        self.cmd_pub = self.create_publisher(Twist, g("cmd_topic"), 10)
        self.status_pub = self.create_publisher(String, "/auto_drive/status", 10)
        # 可靠傳送、只留最新一張：074 實車用盡力傳送（qos_profile_sensor_data）時 640×480 影像每秒只收到約 5 張、
        # 常超過 0.5 s 沒有畫面（同時錄影的可靠訂閱收到 15 張 / 秒、最大間隔 112 ms）
        self.create_subscription(Image, g("image_topic"), self.on_image, QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE))
        self.create_subscription(Bool, "/auto_drive/enable", self.on_enable, 10)
        self.create_timer(1.0 / float(g("rate_hz")), self.tick)
        self.grid, self.pose, self.goal_dir = None, None, None
        p("follow_wall", "none")   # 164："left" = 沿左牆走（run_real 實車預設）；"none" = 原本模型 + 往未知偏
        p("wall_dist_m", 0.35)
        p("explore", False)        # 166：沿牆時左邊沒看過就原地左轉看、掃不到新的就開去灰色區域、掃完回出發點
        self.follow_wall = g("follow_wall") == "left" and self.pilot.depth is not None
        if self.follow_wall:
            wall_cfg = WallConfig(target_m=float(g("wall_dist_m")))
            self.pilot.wall = Explorer(wall_cfg) if g("explore") else WallFollower(wall_cfg)
        elif self.gate.max_run_s <= 0:
            self.gate.max_run_s = 30.0   # 不限時只給沿牆模式（165）
        self.lap, self.lap_done = LapDetector(), None
        if g("explore_unknown") or self.follow_wall:
            latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.create_subscription(OccupancyGrid, "/map", self.on_map, latched)
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)
            self.create_timer(0.1 if self.follow_wall else 0.5, self.update_wall if self.follow_wall else self.update_goal)
        self.last_state = "idle"
        self.last_status = -1e9
        self.get_logger().info(f"就緒：等待 /auto_drive/enable（直走 {cfg.v_fwd} m/s、轉彎 {cfg.turn_w} rad/s、"
                               f"前方 {cfg.approach_m} m 內才照模型轉（0 = 一直照模型）、{cfg.stop_m} m 內不往前、一次最多 {self.gate.max_run_s} s（0 = 不限時））")

    def on_image(self, msg: Image) -> None:
        with self.lock:
            self.latest = msg
        self.gate.on_frame(time.monotonic())

    def on_enable(self, msg: Bool) -> None:
        self.gate.on_enable(msg.data, time.monotonic())

    def on_map(self, msg: OccupancyGrid) -> None:
        self.grid = msg

    def update_goal(self) -> None:
        """從目前的地圖找未知區域最多的方向，交給 pilot（沒有地圖或位姿就不偏）。"""
        self.pilot.goal_heading = None
        if self.grid is None:
            return
        try:
            tf = self.tf_buffer.lookup_transform("map", "base_link", Time()).transform
        except TransformException:
            return
        q, m = tf.rotation, self.grid
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        grid = np.asarray(m.data, np.int8).reshape(m.info.height, m.info.width)
        self.goal_dir = best_direction(grid, (m.info.origin.position.x, m.info.origin.position.y), m.info.resolution,
                                       (tf.translation.x, tf.translation.y), yaw, self.goal_dir)
        if self.goal_dir is not None:
            self.pilot.goal_heading = wrap(self.goal_dir - yaw)

    def update_wall(self) -> None:
        """沿左牆：地圖上左邊 / 前方多遠（沒有地圖或位姿時給 None，只靠深度）。"""
        self.pilot.wall_obs = (None, None)
        if self.grid is None:
            return
        try:
            tf = self.tf_buffer.lookup_transform("map", "base_link", Time()).transform
        except TransformException:
            return
        q, m = tf.rotation, self.grid
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        grid = np.asarray(m.data, np.int8).reshape(m.info.height, m.info.width)
        self.pilot.wall_obs = map_distances(grid, (m.info.origin.position.x, m.info.origin.position.y), m.info.resolution,
                                            (tf.translation.x, tf.translation.y), yaw)
        wall = self.pilot.wall
        if isinstance(wall, Explorer):      # 166：自己決定什麼時候掃完
            wall.observe(grid, (m.info.origin.position.x, m.info.origin.position.y), m.info.resolution,
                         (tf.translation.x, tf.translation.y), yaw, time.monotonic())
            if wall.finished and self.gate.state == "running" and not self.gate.done:
                self.gate.done, self.lap_done = True, "explored"
                self.get_logger().info(f"掃描完成，走了 {wall.travelled:.1f} m，停車")
                wall.restart()
                wall.reset()
        elif self.gate.state == "running" and not self.gate.done:
            lap = self.lap.update((tf.translation.x, tf.translation.y), self.pilot.wall.found)
            if lap is not None:     # 165：繞回來了，停車（和時間到一樣，要關掉再開）
                self.gate.done, self.lap_done = True, lap
                self.get_logger().info(f"繞完一圈（{lap}），走了 {self.lap.travelled:.1f} m，停車")
                self.lap.reset()

    def publish_cmd(self, v: float, w: float) -> None:
        m = Twist()
        m.linear.x, m.angular.z = float(v), float(w)
        self.cmd_pub.publish(m)

    def tick(self) -> None:
        with self.lock:
            msg, self.latest = self.latest, None
        self.pilot.set_active(self.last_state == "running")
        if msg is not None:
            img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, : msg.width * 3].reshape(msg.height, msg.width, 3)
            if msg.encoding.lower().startswith("rgb"):
                img = img[..., ::-1]
            self.frame_stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            self.decision = self.pilot.step(self.frame_stamp, img)
            self.cmd = (self.decision.v, self.decision.w)
        now = time.monotonic()
        state, stopped = self.gate.update(now)
        if state == "idle":
            self.lap_done = None
        if state == "running":
            v, w = self.cmd
            if self.frame_stamp is not None and self.decision is not None and self.decision.clearance is not None:
                age = max(self.get_clock().now().nanoseconds * 1e-9 - self.frame_stamp, 0.0)
                v, w = coast(v, w, self.decision.clearance.center, age, self.stop_m)
            self.publish_cmd(*self.pulser.apply(now, v, w))
        elif state == "stale" or stopped:
            self.publish_cmd(0.0, 0.0)
        changed = state != self.last_state
        if changed:
            self.get_logger().info(f"狀態：{self.last_state} → {state}")
            self.last_state = state
        if msg is not None or changed or now - self.last_status > 0.5:   # 沒有畫面時也每 0.5 s 報一次狀態
            self.last_status = now
            st = {"state": state, "remaining_s": None if self.gate.remaining(now) is None else round(self.gate.remaining(now), 1),
                  "sent": state == "running", **(self.decision.as_dict() if self.decision else {})}
            if self.pilot.wall is not None:
                st["wall"] = self.pilot.wall.state
                st["lap"] = self.lap_done
                st["wall_left_m"] = None if self.pilot.wall_obs[0] is None else round(self.pilot.wall_obs[0], 2)
            if self.pilot.goal_heading is not None:
                st["goal_deg"] = round(math.degrees(self.pilot.goal_heading))
            self.status_pub.publish(String(data=json.dumps(st, ensure_ascii=False)))


def main() -> int:
    rclpy.init()
    node = AutoDrive()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if node.gate.state in ("running", "stale"):
                node.publish_cmd(0.0, 0.0)      # ROS 已經關掉時送不出去；ESP32 橋接 0.5 s 沒收到指令也會停
            node.destroy_node()
        except Exception:
            pass
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
