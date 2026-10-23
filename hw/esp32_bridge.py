"""ESP32 小車橋接節點：UDP ↔ ROS 2（實機用，韌體見 firmware/esp32_car/）。

- 接收 IMU 批次封包，用往返量測把 ESP32 時間戳換成主機時間，發布 /imu/data（sensor_msgs/Imu）。
- 訂閱 /cmd_vel，換算成左右輪 duty，以 cmd_rate_hz 持續送出（ESP32 超過 300 ms 沒收到就停車）。
  /cmd_vel 超過 cmd_timeout_s 沒更新就送 0。

封包格式（little-endian，與韌體的 struct 一致）：
  主機 → ESP32  'C' 指令：  type(c) pad(3x) seq(I) left(f) right(f)                 = 16 bytes
                'S' 同步：  type(c) pad(3x) seq(I) host_ns(Q)                       = 16 bytes
  ESP32 → 主機  'Y' 同步回覆：type(c) pad(3x) seq(I) host_ns(Q) esp_us(Q)            = 24 bytes
                'I' IMU：   type(c) count(B) flags(B) pad(x) seq(I)（8 bytes）+ count × (t_us(Q) ax ay az gx gy gz(6h))（各 20 bytes）

用法：pixi run python hw/esp32_bridge.py --ros-args -p esp32_ip:=192.168.x.x
"""

from __future__ import annotations

import math
import socket
import struct
import threading
import time
from collections import deque

CMD = struct.Struct("<c3xIff")
SYNC_REQ = struct.Struct("<c3xIQ")
SYNC_REPLY = struct.Struct("<c3xIQQ")
IMU_HEADER = struct.Struct("<cBBxI")
IMU_SAMPLE = struct.Struct("<Q6h")

ACCEL_LSB_PER_G = 8192.0        # ±4 g
GYRO_LSB_PER_DPS = 65.5         # ±500 °/s
GRAVITY = 9.80665
FLAG_NAMES = {1: "watchdog 停車", 2: "急停", 4: "I2C 錯誤"}


def parse_imu_packet(data: bytes) -> tuple[int, int, list[tuple[int, tuple[float, float, float], tuple[float, float, float]]]]:
    """回傳 (seq, flags, [(t_us, accel m/s², gyro rad/s), ...])。"""
    _, count, flags, seq = IMU_HEADER.unpack_from(data, 0)
    if len(data) != IMU_HEADER.size + count * IMU_SAMPLE.size:
        raise ValueError(f"IMU 封包長度 {len(data)} 與筆數 {count} 不符")
    samples = []
    for k in range(count):
        t_us, ax, ay, az, gx, gy, gz = IMU_SAMPLE.unpack_from(data, IMU_HEADER.size + k * IMU_SAMPLE.size)
        a = tuple(v / ACCEL_LSB_PER_G * GRAVITY for v in (ax, ay, az))
        g = tuple(math.radians(v / GYRO_LSB_PER_DPS) for v in (gx, gy, gz))
        samples.append((t_us, a, g))
    return seq, flags, samples


def wheel_duties(v: float, w: float, track_width: float, max_wheel_speed: float, min_duty: float) -> tuple[float, float]:
    """差速運動學 → 左右輪 duty（-1..1）。沒有編碼器，duty 與輪速視為線性；
    min_duty 補償馬達靜摩擦（太小的 duty 輪子不會轉），指令接近 0 時直接給 0。"""
    out = []
    for speed in (v - w * track_width / 2, v + w * track_width / 2):
        d = max(-1.0, min(1.0, speed / max_wheel_speed))
        if abs(d) < 0.01:
            out.append(0.0)
        else:
            out.append(math.copysign(min_duty + (1.0 - min_duty) * abs(d), d))
    return out[0], out[1]


class PingSync:
    """主機發起的往返量測，估計 host_time − esp_time（秒）。取視窗內往返最短的樣本。
    視窗短（10 s）是為了限制晶振漂移的影響（ESP32 約 ±20 ppm，10 s 內 < 0.2 ms）。"""

    def __init__(self, window_s: float = 10.0):
        self.window_s = window_s
        self.samples: deque[tuple[float, float, float]] = deque()   # (收到時間, rtt, offset)

    def add(self, host_send_s: float, host_recv_s: float, esp_s: float) -> None:
        rtt = host_recv_s - host_send_s
        if rtt < 0:
            return
        self.samples.append((host_recv_s, rtt, (host_send_s + host_recv_s) / 2 - esp_s))
        while self.samples and host_recv_s - self.samples[0][0] > self.window_s:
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

    def to_host(self, esp_s: float) -> float:
        return esp_s + self.offset


def main() -> int:
    import rclpy
    from geometry_msgs.msg import Twist
    from rclpy.node import Node
    from sensor_msgs.msg import Imu

    from phone.phone_bridge import ros_stamp

    class Esp32Bridge(Node):
        def __init__(self) -> None:
            super().__init__("esp32_bridge")
            p = self.declare_parameter
            p("esp32_ip", "")
            p("esp32_port", 9870)
            p("local_port", 9871)
            p("imu_frame", "imu_link")
            p("track_width", 0.20)        # 左右輪距（m），實測後填入
            p("max_wheel_speed", 0.50)    # duty = 1 時的輪速（m/s），實測後填入
            p("min_duty", 0.25)           # 輪子剛好開始轉的 duty，實測後填入
            p("cmd_rate_hz", 20.0)
            p("cmd_timeout_s", 0.5)
            p("sync_rate_hz", 10.0)
            g = lambda n: self.get_parameter(n).value
            if not g("esp32_ip"):
                raise SystemExit("需要 -p esp32_ip:=<ESP32 的 IP>（韌體開機時會從序列埠印出）")
            self.esp = (g("esp32_ip"), g("esp32_port"))
            self.frame = g("imu_frame")
            self.kin = (g("track_width"), g("max_wheel_speed"), g("min_duty"))
            self.cmd_timeout = g("cmd_timeout_s")
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.bind(("0.0.0.0", g("local_port")))
            self.sock.settimeout(0.2)
            self.sync = PingSync()
            self.pending: dict[int, float] = {}
            self.seq = 0
            self.cmd = (0.0, 0.0)
            self.cmd_time = 0.0
            self.last_imu_seq = None
            self.stats = {"imu": 0, "lost_packets": 0, "flags": 0}
            self.imu_pub = self.create_publisher(Imu, "/imu/data", 200)
            self.create_subscription(Twist, "/cmd_vel", self.on_cmd, 10)
            self.create_timer(1.0 / g("cmd_rate_hz"), self.send_cmd)
            self.create_timer(1.0 / g("sync_rate_hz"), self.send_sync)
            self.create_timer(5.0, self.report)
            threading.Thread(target=self.receive_loop, daemon=True).start()

        def next_seq(self) -> int:
            self.seq = (self.seq + 1) & 0xFFFFFFFF
            return self.seq

        def on_cmd(self, msg: Twist) -> None:
            self.cmd = (msg.linear.x, msg.angular.z)
            self.cmd_time = time.monotonic()

        def send_cmd(self) -> None:
            v, w = self.cmd if time.monotonic() - self.cmd_time < self.cmd_timeout else (0.0, 0.0)
            left, right = wheel_duties(v, w, *self.kin)
            self.sock.sendto(CMD.pack(b"C", self.next_seq(), left, right), self.esp)

        def send_sync(self) -> None:
            seq = self.next_seq()
            now = time.time()
            self.pending[seq] = now
            for old in [s for s, t in self.pending.items() if now - t > 2.0]:
                del self.pending[old]
            self.sock.sendto(SYNC_REQ.pack(b"S", seq, time.time_ns()), self.esp)

        def receive_loop(self) -> None:
            while rclpy.ok():
                try:
                    data, _ = self.sock.recvfrom(2048)
                except socket.timeout:
                    continue
                recv = time.time()
                if data[:1] == b"Y" and len(data) == SYNC_REPLY.size:
                    _, seq, _, esp_us = SYNC_REPLY.unpack(data)
                    sent = self.pending.pop(seq, None)
                    if sent is not None:
                        self.sync.add(sent, recv, esp_us * 1e-6)
                elif data[:1] == b"I" and self.sync.ready:
                    self.publish_imu(data)

        def publish_imu(self, data: bytes) -> None:
            seq, flags, samples = parse_imu_packet(data)
            if self.last_imu_seq is not None and seq != (self.last_imu_seq + 1) & 0xFFFFFFFF:
                self.stats["lost_packets"] += 1
            self.last_imu_seq = seq
            if flags & 6:
                self.stats["flags"] += 1
            for t_us, a, w in samples:
                msg = Imu()
                msg.header.stamp = ros_stamp(self.sync.to_host(t_us * 1e-6))
                msg.header.frame_id = self.frame
                msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z = a
                msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z = w
                msg.orientation_covariance[0] = -1.0   # 不提供姿態
                self.imu_pub.publish(msg)
                self.stats["imu"] += 1

        def report(self) -> None:
            if not self.sync.ready:
                self.get_logger().warn(f"還沒收到 ESP32 的同步回覆（{self.esp[0]}:{self.esp[1]}）")
                return
            self.get_logger().info(f"IMU {self.stats['imu'] / 5.0:.0f} Hz、遺失封包 {self.stats['lost_packets']}、"
                                   f"異常旗標 {self.stats['flags']}、最短往返 {self.sync.min_rtt * 1e3:.1f} ms")
            self.stats = {"imu": 0, "lost_packets": 0, "flags": 0}

    rclpy.init()
    node = Esp32Bridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # 離開前送一次 0，不等 watchdog
        node.sock.sendto(CMD.pack(b"C", node.next_seq(), 0.0, 0.0), node.esp)
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    raise SystemExit(main())
