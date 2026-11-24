"""自動駕駛節點（更新紀錄 073）：手機畫面 → 行為模仿模型（左 / 直 / 右）+ 單目深度安全層 → /cmd_vel。

決策在 drive/autopilot.py（離線重播 drive/auto_replay.py 用同一份）。這個節點只管什麼時候可以發布：
  - 預設不開：要收到 /auto_drive/enable（std_msgs/Bool）true 才開；遙控網頁（hw/teleop_web.py）按「開始自動駕駛」後每 50 ms 送一次，
    enable_timeout_s 內沒收到（網頁關掉、斷線、手機鎖螢幕）就停
  - 一次最多開 max_run_s 秒，時間到停車；要先關掉再開才會重新計時
  - 畫面超過 stale_s 沒更新（手機斷線、自動鎖定）就送 0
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
import sys
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drive.autopilot import PilotConfig, RunGate, load_pilot  # noqa: E402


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
        p("max_run_s", 30.0)
        p("enable_timeout_s", 0.5)
        p("stale_s", 0.5)
        p("rate_hz", 20.0)
        p("torch_threads", 2)
        g = lambda name: self.get_parameter(name).value
        cfg = PilotConfig(**{k: float(g(k)) for k in ("v_fwd", "turn_w", "turn_v", "ema_s", "margin", "stop_m", "release_m")})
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
        self.latest = None
        self.lock = threading.Lock()
        self.cmd_pub = self.create_publisher(Twist, g("cmd_topic"), 10)
        self.status_pub = self.create_publisher(String, "/auto_drive/status", 10)
        self.create_subscription(Image, g("image_topic"), self.on_image, qos_profile_sensor_data)
        self.create_subscription(Bool, "/auto_drive/enable", self.on_enable, 10)
        self.create_timer(1.0 / float(g("rate_hz")), self.tick)
        self.last_state = "idle"
        self.last_status = -1e9
        self.get_logger().info(f"就緒：等待 /auto_drive/enable（直走 {cfg.v_fwd} m/s、轉彎 {cfg.turn_w} rad/s、"
                               f"前方 {cfg.stop_m} m 內不往前、一次最多 {g('max_run_s')} s）")

    def on_image(self, msg: Image) -> None:
        with self.lock:
            self.latest = msg
        self.gate.on_frame(time.monotonic())

    def on_enable(self, msg: Bool) -> None:
        self.gate.on_enable(msg.data, time.monotonic())

    def publish_cmd(self, v: float, w: float) -> None:
        m = Twist()
        m.linear.x, m.angular.z = float(v), float(w)
        self.cmd_pub.publish(m)

    def tick(self) -> None:
        with self.lock:
            msg, self.latest = self.latest, None
        if msg is not None:
            img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, : msg.width * 3].reshape(msg.height, msg.width, 3)
            if msg.encoding.lower().startswith("rgb"):
                img = img[..., ::-1]
            self.decision = self.pilot.step(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, img)
            self.cmd = (self.decision.v, self.decision.w)
        now = time.monotonic()
        state, stopped = self.gate.update(now)
        if state == "running":
            self.publish_cmd(*self.cmd)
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
