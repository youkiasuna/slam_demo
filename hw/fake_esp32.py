"""假的 ESP32：在本機模擬韌體的 UDP 行為，給測試與沒有硬體時試跑橋接節點用。

  pixi run python hw/fake_esp32.py            # 監聽 127.0.0.1:9870
  pixi run python hw/esp32_selftest.py --ip 127.0.0.1

行為與 firmware/esp32_car/esp32_car.ino 相同：回覆 SYNC、以 200 Hz 產生 IMU（靜止：重力 + 白噪聲 + 小 bias），
每 10 筆送一包給最後一個傳封包來的位址；超過 300 ms 沒收到指令時旗標 bit0 = 1。
--wheels：像 USE_ENCODERS 1 的韌體一樣每 20 ms 送 'W' 封包，輪子照收到的 duty 轉（duty 1 = max_wheel_speed m/s，不模擬慣性）。
馬達模型（給 hw/calib_motor.py 測試，更新紀錄 062；預設全關，行為和之前相同）：--min-duty 死區、--motor-tau 一階延遲、
--right-gain 右輪比左輪快多少、--track-effective > 0 時陀螺儀 z 照 (右 − 左) / 等效輪距 轉（原地轉的側滑算在等效輪距裡）。
時鐘：ESP32 的 µs 時間 = (主機時間 − 開機時間) × (1 + drift_ppm × 1e-6)。
"""

from __future__ import annotations

import argparse
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hw.esp32_bridge import (ACCEL_LSB_PER_G, CMD, GRAVITY, GYRO_LSB_PER_DPS, IMU_HEADER, IMU_SAMPLE,  # noqa: E402
                             SYNC_REPLY, SYNC_REQ, WHEEL)


class FakeEsp32:
    def __init__(self, port: int = 9870, drift_ppm: float = 20.0, accel_noise: float = 0.03,
                 gyro_noise: float = 0.0007, seed: int = 0, wheels: bool = False, counts_per_rev: int = 1320,
                 wheel_radius: float = 0.0325, max_wheel_speed: float = 0.5, min_duty: float = 0.0,
                 motor_tau: float = 0.0, right_gain: float = 1.0, track_effective: float = 0.0):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", port))
        self.sock.settimeout(0.001)
        self.boot = time.time()
        self.drift = drift_ppm * 1e-6
        self.accel_noise, self.gyro_noise = accel_noise, gyro_noise
        self.rng = np.random.default_rng(seed)
        self.host = None
        self.last_cmd = -1.0
        self.wheels = (0.0, 0.0)
        self.running = True
        self.send_wheels = wheels
        self.ticks_per_m = counts_per_rev / (2 * np.pi * wheel_radius)
        self.max_wheel_speed = max_wheel_speed
        self.ticks = [0.0, 0.0]
        self.min_duty, self.motor_tau, self.gains, self.track_eff = min_duty, motor_tau, (1.0, right_gain), track_effective
        self.vel = [0.0, 0.0]

    def target_speed(self, k: int) -> float:
        d = self.wheels[k]
        mag = max(0.0, abs(d) - self.min_duty) / (1.0 - self.min_duty)
        return float(np.copysign(mag * self.max_wheel_speed * self.gains[k], d))

    def wheel_speed(self, k: int) -> float:
        return self.vel[k] if self.motor_tau > 0 else self.target_speed(k)

    def esp_us(self) -> int:
        return int((time.time() - self.boot) * (1 + self.drift) * 1e6)

    def run(self) -> None:
        batch, seq, next_sample = [], 0, time.time()
        wheel_seq, next_wheel = 0, time.time()
        while self.running:
            try:
                data, addr = self.sock.recvfrom(64)
                self.host = addr
                if data[:1] == b"C" and len(data) == CMD.size:
                    _, _, left, right = CMD.unpack(data)
                    self.wheels, self.last_cmd = (left, right), time.time()
                elif data[:1] == b"S" and len(data) == SYNC_REQ.size:
                    _, s, host_ns = SYNC_REQ.unpack(data)
                    self.sock.sendto(SYNC_REPLY.pack(b"Y", s, host_ns, self.esp_us()), addr)
            except socket.timeout:
                pass
            now = time.time()
            if time.time() - self.last_cmd > 0.3:
                self.wheels = (0.0, 0.0)
            while self.send_wheels and now >= next_wheel:
                for k in range(2):
                    self.ticks[k] += self.wheel_speed(k) * self.ticks_per_m * 0.02
                if self.host is not None:
                    self.sock.sendto(WHEEL.pack(b"W", wheel_seq, self.esp_us(), int(self.ticks[0]), int(self.ticks[1])), self.host)
                wheel_seq += 1
                next_wheel += 0.02
            while now >= next_sample:
                a = np.array([0.0, 0.0, GRAVITY]) + self.rng.normal(0, self.accel_noise, 3)
                g = np.array([0.002, -0.001, 0.0005]) + self.rng.normal(0, self.gyro_noise, 3)
                if self.motor_tau > 0:
                    for k in range(2):
                        self.vel[k] += (self.target_speed(k) - self.vel[k]) * min(1.0, 0.005 / self.motor_tau)
                if self.track_eff > 0:
                    g[2] += (self.wheel_speed(1) - self.wheel_speed(0)) / self.track_eff
                raw_a = np.round(a / GRAVITY * ACCEL_LSB_PER_G).astype(int)
                raw_g = np.round(np.degrees(g) * GYRO_LSB_PER_DPS).astype(int)
                batch.append(IMU_SAMPLE.pack(self.esp_us(), *raw_a, *raw_g))
                next_sample += 0.005
                if len(batch) == 10:
                    flags = 1 if self.wheels == (0.0, 0.0) else 0
                    if self.host is not None:
                        self.sock.sendto(IMU_HEADER.pack(b"I", 10, flags, seq) + b"".join(batch), self.host)
                    batch, seq = [], seq + 1

    def start(self) -> "FakeEsp32":
        threading.Thread(target=self.run, daemon=True).start()
        return self

    def stop(self) -> None:
        self.running = False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=9870)
    parser.add_argument("--drift-ppm", type=float, default=20.0)
    parser.add_argument("--wheels", action="store_true", help="也送輪速編碼器的 'W' 封包")
    parser.add_argument("--max-wheel-speed", type=float, default=0.5)
    parser.add_argument("--min-duty", type=float, default=0.0)
    parser.add_argument("--motor-tau", type=float, default=0.0)
    parser.add_argument("--right-gain", type=float, default=1.0)
    parser.add_argument("--track-effective", type=float, default=0.0)
    args = parser.parse_args()
    fake = FakeEsp32(args.port, args.drift_ppm, wheels=args.wheels, max_wheel_speed=args.max_wheel_speed,
                     min_duty=args.min_duty, motor_tau=args.motor_tau, right_gain=args.right_gain,
                     track_effective=args.track_effective).start()
    print(f"假 ESP32 監聽 127.0.0.1:{args.port}，Ctrl+C 結束")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        fake.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
