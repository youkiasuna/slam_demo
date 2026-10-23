"""假的 ESP32：在本機模擬韌體的 UDP 行為，給測試與沒有硬體時試跑橋接節點用。

  pixi run python hw/fake_esp32.py            # 監聽 127.0.0.1:9870
  pixi run python hw/esp32_selftest.py --ip 127.0.0.1

行為與 firmware/esp32_car/esp32_car.ino 相同：回覆 SYNC、以 200 Hz 產生 IMU（靜止：重力 + 白噪聲 + 小 bias），
每 10 筆送一包給最後一個傳封包來的位址；超過 300 ms 沒收到指令時旗標 bit0 = 1。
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
                             SYNC_REPLY, SYNC_REQ)


class FakeEsp32:
    def __init__(self, port: int = 9870, drift_ppm: float = 20.0, accel_noise: float = 0.03,
                 gyro_noise: float = 0.0007, seed: int = 0):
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

    def esp_us(self) -> int:
        return int((time.time() - self.boot) * (1 + self.drift) * 1e6)

    def run(self) -> None:
        batch, seq, next_sample = [], 0, time.time()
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
            while now >= next_sample:
                a = np.array([0.0, 0.0, GRAVITY]) + self.rng.normal(0, self.accel_noise, 3)
                g = np.array([0.002, -0.001, 0.0005]) + self.rng.normal(0, self.gyro_noise, 3)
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
    args = parser.parse_args()
    fake = FakeEsp32(args.port, args.drift_ppm).start()
    print(f"假 ESP32 監聽 127.0.0.1:{args.port}，Ctrl+C 結束")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        fake.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
