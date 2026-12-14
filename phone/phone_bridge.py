"""手機感測器串流 → ROS 2：提供 HTTPS 網頁給手機開啟，透過 WebSocket 接收影像與 IMU，發布成 ROS 話題。

發布：
  /camera/image_raw    sensor_msgs/Image（bgr8）
  /camera/camera_info  sensor_msgs/CameraInfo（內參來自 phone_camera.yaml，校正前為估計值）
  /imu/data            sensor_msgs/Imu（frame imu_link，手機座標：x 右、y 上、z 朝向使用者）；--imu-topic 可改。
                       實車第一版 IMU 用 ESP32 的 MPU6050（hw/esp32_bridge.py 發布 /imu/data），手機 IMU 改發 /phone/imu 只錄不用

去畸變：phone_camera.yaml 有校正（解析度相符、有 distortion）時，影像在這裡就去畸變，camera_info 給去畸變後的內參、畸變 0，
之後所有節點都當無畸變針孔相機（phone/camera_model.py；hw/make_car_manifest.py 用同一個函式算 OpenVINS 的內參）。

時間同步：手機每 500 ms 送一次往返量測，取最近 30 秒內往返最短的樣本估計「電腦時鐘 − 手機時鐘」。
影像與 IMU 都用手機同一個時鐘標時間，所以兩者之間只剩固定延遲，可由 OpenVINS 的時間偏移估計吸收。
每次連線重新同步（不同手機的時鐘不同）。

同時只收一台手機：別的 IP 再連進來會被拒絕（網頁顯示原因），同一個 IP 重連就取代舊連線（舊的可能已經斷了還沒發現）。
2026-11-05 實測兩台同時連時，兩台的影像混在一起、時鐘樣本互相干擾，後連的那台 2220 筆被當成時間倒退丟掉。
影像大小：給 --expect-size（run_real.sh 用 car.yaml 的相機解析度）或這次連線第一張決定，之後大小不同的影像丟掉
（手機轉向時瀏覽器會改成直的畫面，錄影裡混兩種大小 OpenVINS 不能用）。

用法：python phone/phone_bridge.py --port 8443 ，手機 Chrome 開 https://<電腦IP>:8443
（自簽憑證，第一次要按「繼續前往」）
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import socket
import ssl
import struct
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import rclpy
import yaml
from aiohttp import WSMsgType, web
from sensor_msgs.msg import CameraInfo, Image, Imu

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from camera_model import CameraModel  # noqa: E402


class ClockSync:
    """估計 host_time − phone_time（秒）。取視窗內往返時間最短的樣本，網路抖動最小。"""

    def __init__(self, window_s: float = 30.0):
        self.window_s = window_s
        self.samples: deque[tuple[float, float, float]] = deque()   # (加入時間, rtt, offset)

    def add(self, t0_ms: float, t1_ms: float, host_s: float, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        rtt = (t1_ms - t0_ms) / 1000.0
        if rtt < 0:
            return
        self.samples.append((now, rtt, host_s - (t0_ms + t1_ms) / 2000.0))
        while self.samples and now - self.samples[0][0] > self.window_s:
            self.samples.popleft()

    @property
    def ready(self) -> bool:
        return bool(self.samples)

    @property
    def offset(self) -> float:
        return min(self.samples, key=lambda s: s[1])[2]

    @property
    def min_rtt(self) -> float:
        return min(s[1] for s in self.samples)

    def to_host(self, phone_ms: float) -> float:
        return phone_ms / 1000.0 + self.offset


def ros_stamp(t: float):
    from builtin_interfaces.msg import Time
    sec = int(math.floor(t))
    return Time(sec=sec, nanosec=int(round((t - sec) * 1e9)) % 1_000_000_000)


def ensure_cert(cert_dir: Path, ips: list[str]) -> tuple[Path, Path]:
    cert, key = cert_dir / "cert.pem", cert_dir / "key.pem"
    if cert.exists() and key.exists():
        return cert, key
    cert_dir.mkdir(parents=True, exist_ok=True)
    san = ",".join([f"IP:{ip}" for ip in ips] + ["DNS:localhost"])
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "825",
                    "-keyout", str(key), "-out", str(cert), "-subj", "/CN=slam-demo-phone",
                    "-addext", f"subjectAltName={san}"], check=True, capture_output=True)
    return cert, key


def local_ips() -> list[str]:
    out = subprocess.run(["hostname", "-I"], capture_output=True, text=True).stdout.split()
    return [ip for ip in out if ":" not in ip] or ["127.0.0.1"]


def lens_mismatch(cfg: dict, label: str | None) -> str | None:
    """內參檔的 lens（校正時用的鏡頭名稱，可以是清單：中文 / 英文語系）和網頁實際開的鏡頭不同時回傳警告（123）。
    內參檔沒寫 lens 或網頁沒回報（舊網頁）時不檢查。"""
    want = cfg.get("lens")
    if not want or label is None:
        return None
    want = [want] if isinstance(want, str) else list(want)
    if label.strip() in want:
        return None
    return f"手機開的鏡頭是「{label}」，內參檔是用 {want} 校正的：內參對不上，網頁的「鏡頭」要選對，或換對應的內參檔"


class PhoneBridge:
    def __init__(self, node, camera_cfg: dict, imu_topic: str = "/imu/data", expect_size: tuple[int, int] | None = None):
        self.node = node
        self.cfg = camera_cfg
        self.model = None   # 第一張影像決定解析度後建立
        self.image_pub = node.create_publisher(Image, "/camera/image_raw", 10)
        self.info_pub = node.create_publisher(CameraInfo, "/camera/camera_info", 10)
        self.imu_pub = node.create_publisher(Imu, imu_topic, 400)
        self.sync = ClockSync()
        self.last_imu_t = -math.inf
        self.last_frame_t = -math.inf
        self.stats = {"frames": 0, "imu": 0, "dropped_before_sync": 0, "out_of_order": 0, "wrong_size": 0, "rejected": 0}
        self.cam_stats: list[dict] = []   # 網頁每秒回報的手機端狀態（079）
        self.expect_size = expect_size
        self.size = None      # 這次連線的影像大小
        self.active = None    # (WebSocketResponse, IP)：目前連線的手機

    def camera_info(self, width: int, height: int, stamp) -> CameraInfo:
        info = CameraInfo()
        info.header.stamp, info.header.frame_id = stamp, "camera_optical_frame"
        info.width, info.height = width, height
        if self.model is None or (self.model.width, self.model.height) != (width, height):
            self.model = CameraModel(self.cfg, width, height)
            self.node.get_logger().info(f"相機 {width}×{height}：{'已校正、去畸變' if self.model.calibrated else '未校正，用視角估計'}，"
                                        f"內參 {tuple(round(v, 1) for v in self.model.intrinsics)}")
        fx, fy, cx, cy = self.model.intrinsics
        info.distortion_model = "plumb_bob"
        info.d = [0.0] * 5   # 已去畸變
        info.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
        info.r = [1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0]
        info.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        return info

    def on_frame(self, data: bytes) -> None:
        t_ms, width, height = struct.unpack_from("<dII", data, 0)
        if not self.sync.ready:
            self.stats["dropped_before_sync"] += 1
            return
        want = self.expect_size or self.size
        if want and (width, height) != want:
            self.stats["wrong_size"] += 1
            if self.stats["wrong_size"] % 50 == 1:
                self.node.get_logger().warn(f"影像 {width}×{height}，要 {want[0]}×{want[1]}，丟掉"
                                            "（手機轉向了：轉回橫向後按停止再開始）")
            return
        self.size = (width, height)
        t = self.sync.to_host(t_ms)
        if t <= self.last_frame_t:
            self.stats["out_of_order"] += 1
            return
        img = cv2.imdecode(np.frombuffer(data[16:], np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return
        if self.model is None or (self.model.width, self.model.height) != (img.shape[1], img.shape[0]):
            self.camera_info(img.shape[1], img.shape[0], ros_stamp(t))   # 建立相機模型
        img = self.model.rectify(img)
        self.last_frame_t = t
        stamp = ros_stamp(t)
        msg = Image()
        msg.header.stamp, msg.header.frame_id = stamp, "camera_optical_frame"
        msg.height, msg.width = img.shape[:2]
        msg.encoding, msg.is_bigendian, msg.step = "bgr8", 0, img.shape[1] * 3
        msg.data = img.tobytes()
        self.image_pub.publish(msg)
        self.info_pub.publish(self.camera_info(img.shape[1], img.shape[0], stamp))
        self.stats["frames"] += 1

    def on_imu(self, samples: list) -> None:
        if not self.sync.ready:
            self.stats["dropped_before_sync"] += len(samples)
            return
        for t_ms, ax, ay, az, gx, gy, gz in samples:
            t = self.sync.to_host(t_ms)
            if t <= self.last_imu_t:
                self.stats["out_of_order"] += 1
                continue
            self.last_imu_t = t
            msg = Imu()
            msg.header.stamp, msg.header.frame_id = ros_stamp(t), "imu_link"
            msg.orientation_covariance[0] = -1.0   # 不提供姿態
            msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z = float(gx), float(gy), float(gz)
            msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z = float(ax), float(ay), float(az)
            self.imu_pub.publish(msg)
            self.stats["imu"] += 1

    def admit(self, remote: str) -> str:
        """新連線怎麼處理：new（沒有手機連著）、replace（同一個 IP 重連）、reject（別台手機已經連著）。"""
        if self.active is None:
            return "new"
        return "replace" if self.active[1] == remote else "reject"

    async def websocket(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(max_msg_size=8 * 1024 * 1024)
        await ws.prepare(request)
        action = self.admit(request.remote)
        if action == "reject":
            self.stats["rejected"] += 1
            self.node.get_logger().warn(f"拒絕 {request.remote}：{self.active[1]} 已經連著（同時只收一台手機）")
            await ws.send_str(json.dumps({"type": "busy", "active": self.active[1]}))
            await ws.close()
            return ws
        if action == "replace":
            await self.active[0].close()
        self.active, self.sync, self.size = (ws, request.remote), ClockSync(), None
        self.node.get_logger().info(f"手機已連線：{request.remote}")
        try:
            await self.receive(ws)
        finally:
            if self.active and self.active[0] is ws:
                self.active = None
        self.node.get_logger().info(f"手機已斷線；統計 {self.stats}")
        return ws

    async def receive(self, ws: web.WebSocketResponse) -> None:
        async for msg in ws:
            if msg.type == WSMsgType.BINARY:
                self.on_frame(msg.data)
            elif msg.type == WSMsgType.TEXT:
                m = json.loads(msg.data)
                kind = m.get("type")
                if kind == "ping":
                    await ws.send_str(json.dumps({"type": "pong", "t0": m["t0"], "ts": time.time()}))
                elif kind == "sync":
                    self.sync.add(m["t0"], m["t1"], m["ts"])
                elif kind == "imu":
                    self.on_imu(m["samples"])
                elif kind == "hello":
                    self.node.get_logger().info(f"手機資訊：{json.dumps(m, ensure_ascii=False)}")
                    warn = lens_mismatch(self.cfg, (m.get("lens") or {}).get("label"))
                    if warn:
                        self.node.get_logger().error(warn)
                elif kind == "camera":   # 網頁回報的相機能力 / 設定 / 鏡頭列表 / 畫面時間來源（079，只記錄）
                    self.node.get_logger().info(f"手機相機：{json.dumps(m, ensure_ascii=False)}")
                elif kind == "camera_stats":   # 網頁每秒的 JPEG 編碼時間、傳送緩衝、跳過張數（079），report_loop 每 5 s 印一次最差的
                    self.cam_stats.append(m)

    async def status(self, request: web.Request) -> web.Response:
        body = dict(self.stats)
        if self.sync.ready:
            body.update(clock_offset_s=self.sync.offset, min_rtt_ms=1000 * self.sync.min_rtt)
        return web.json_response(body)


async def report_loop(bridge: PhoneBridge, period: float = 5.0) -> None:
    last = dict(bridge.stats)
    while True:
        await asyncio.sleep(period)
        now = dict(bridge.stats)
        fps = (now["frames"] - last["frames"]) / period
        imu = (now["imu"] - last["imu"]) / period
        rtt = f"{1000 * bridge.sync.min_rtt:.1f} ms" if bridge.sync.ready else "—"
        cam = ""
        if bridge.cam_stats:
            cs, bridge.cam_stats = bridge.cam_stats, []
            cam = (f"；手機端 JPEG 編碼最大 {max(c.get('enc_ms_max', 0) for c in cs):.0f} ms、傳送緩衝最大 {max(c.get('buf_max_kb', 0) for c in cs):.0f} KB、"
                   f"跳過 {sum(c.get('skipped', 0) for c in cs)} 張、{cs[-1].get('kb_per_s', 0)} KB/s（{cs[-1].get('send_mode', '?')}、品質 {cs[-1].get('jpeg_q', '?')}）")
        if fps or imu:
            bridge.node.get_logger().info(f"影像 {fps:.1f} Hz、IMU {imu:.0f} Hz、最小往返 {rtt}{cam}")
        last = now


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8443)
    parser.add_argument("--camera-config", type=Path, default=HERE / "phone_camera.yaml")
    parser.add_argument("--cert-dir", type=Path, default=HERE / "certs")
    parser.add_argument("--no-tls", action="store_true", help="只用於本機測試；手機瀏覽器需要 HTTPS 才能開相機")
    parser.add_argument("--imu-topic", default="/imu/data", help="手機 IMU 的話題；IMU 用 ESP32 的 MPU6050 時給 /phone/imu")
    parser.add_argument("--expect-size", default="", help="只收這個大小的影像，例如 640x480（run_real.sh 用 car.yaml 的相機解析度）")
    args = parser.parse_args()
    expect = tuple(int(v) for v in args.expect_size.lower().split("x")) if args.expect_size else None
    cfg = yaml.safe_load(args.camera_config.read_text(encoding="utf-8")) if args.camera_config.exists() else {}
    rclpy.init()
    node = rclpy.create_node("phone_bridge")
    bridge = PhoneBridge(node, cfg or {}, args.imu_topic, expect)
    app = web.Application()
    app.router.add_get("/", lambda r: web.FileResponse(HERE / "static" / "index.html"))
    app.router.add_get("/ws", bridge.websocket)
    app.router.add_get("/status", bridge.status)
    ssl_ctx = None
    ips = local_ips()
    if not args.no_tls:
        cert, key = ensure_cert(args.cert_dir, ips)
        ssl_ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
        ssl_ctx.load_cert_chain(cert, key)
    scheme = "http" if args.no_tls else "https"
    for ip in ips:
        node.get_logger().info(f"手機請開啟 {scheme}://{ip}:{args.port}")

    async def run() -> None:
        runner = web.AppRunner(app)
        await runner.setup()
        await web.TCPSite(runner, "0.0.0.0", args.port, ssl_context=ssl_ctx).start()
        await report_loop(bridge)

    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
