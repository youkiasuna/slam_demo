"""ESP32 小車上線自檢（不需要 ROS）。接好線、燒好韌體後先跑這個：

  pixi run python hw/esp32_selftest.py --ip <ESP32 IP>                 # 時鐘同步 + IMU 靜止檢查（車子放著不要動）
  pixi run python hw/esp32_selftest.py --ip <ESP32 IP> --wheels-lifted # 另外測馬達方向（輪子必須架空）

檢查項目：
  1. 時鐘同步：往返時間（WiFi 品質）、偏移量穩定度
  2. IMU：取樣率、封包遺失、時間戳間隔抖動、重力大小、靜止噪聲與 bias、韌體旗標
  3. 馬達（選用）：左輪前、右輪前、兩輪後退各 1 秒，由人眼確認方向；最後確認 watchdog 會自動停車
結果另存 JSON（--out）。
"""

from __future__ import annotations

import argparse
import json
import math
import socket
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hw.esp32_bridge import CMD, FLAG_NAMES, SYNC_REPLY, SYNC_REQ, PingSync, parse_imu_packet  # noqa: E402

GRAVITY = 9.80665
# 靜止噪聲的檢查門檻：沒有量測依據的初值（0.005 °/s/√Hz、400 µg/√Hz 換算到 DLPF 44 Hz 的頻寬，1.57 × 44 Hz）；
# 實車用 hw/calib_imu.py noise 量過後以那個為準（更新紀錄 062）
ACCEL_NOISE_EXPECTED = 400e-6 * GRAVITY * math.sqrt(1.57 * 44)          # 約 0.033 m/s²
GYRO_NOISE_EXPECTED = math.radians(0.005) * math.sqrt(1.57 * 44)        # 約 0.0007 rad/s


class Link:
    def __init__(self, ip: str, port: int, local_port: int):
        self.esp = (ip, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", local_port))
        self.sock.settimeout(0.02)
        self.seq = 0
        self.pending: dict[int, float] = {}
        self.sync = PingSync(window_s=60.0)
        self.rtts: list[float] = []
        self.offsets: list[tuple[float, float]] = []   # (收到時間, 偏移量)
        self.imu_packets: list[tuple[int, int, list]] = []

    def next_seq(self) -> int:
        self.seq += 1
        return self.seq

    def ping(self) -> None:
        seq = self.next_seq()
        self.pending[seq] = time.time()
        self.sock.sendto(SYNC_REQ.pack(b"S", seq, time.time_ns()), self.esp)

    def command(self, left: float, right: float) -> None:
        self.sock.sendto(CMD.pack(b"C", self.next_seq(), left, right), self.esp)

    def pump(self, duration_s: float, ping_hz: float = 10.0, cmd: tuple[float, float] | None = None,
             cmd_hz: float = 20.0) -> None:
        """在 duration_s 內收封包，並以固定頻率送同步請求與（選用）馬達指令。"""
        end = time.time() + duration_s
        next_ping = next_cmd = time.time()
        while time.time() < end:
            now = time.time()
            if now >= next_ping:
                self.ping()
                next_ping += 1.0 / ping_hz
            if cmd is not None and now >= next_cmd:
                self.command(*cmd)
                next_cmd += 1.0 / cmd_hz
            try:
                data, addr = self.sock.recvfrom(2048)
            except socket.timeout:
                continue
            if addr[0] != self.esp[0]:   # 只收指定 ESP32 的封包（072）
                continue
            recv = time.time()
            if data[:1] == b"Y" and len(data) == SYNC_REPLY.size:
                _, seq, _, esp_us = SYNC_REPLY.unpack(data)
                sent = self.pending.pop(seq, None)
                if sent is not None:
                    self.sync.add(sent, recv, esp_us * 1e-6)
                    self.rtts.append(recv - sent)
                    self.offsets.append((recv, (sent + recv) / 2 - esp_us * 1e-6))
            elif data[:1] == b"I":
                self.imu_packets.append(parse_imu_packet(data))


def imu_report(packets: list) -> dict:
    if not packets:
        return {"ok": False, "error": "沒有收到 IMU 封包（檢查 MPU6050 接線、INT 腳）"}
    seqs = [p[0] for p in packets]
    lost = sum((b - a - 1) for a, b in zip(seqs, seqs[1:]) if b > a)
    flags = 0
    for p in packets:
        flags |= p[1]
    samples = [s for p in packets for s in p[2]]
    t = np.array([s[0] for s in samples], dtype=np.float64) * 1e-6
    a = np.array([s[1] for s in samples])
    g = np.array([s[2] for s in samples])
    dt = np.diff(t)
    rate = (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 else 0.0
    acc_std, gyro_std = a.std(axis=0), g.std(axis=0)
    report = {
        "samples": len(samples),
        "rate_hz": round(rate, 1),
        "packets_lost": int(lost),
        "dt_ms": {"median": round(float(np.median(dt)) * 1e3, 3), "std": round(float(dt.std()) * 1e3, 3),
                  "max": round(float(dt.max()) * 1e3, 3)},
        "gravity_m_s2": round(float(np.linalg.norm(a.mean(axis=0))), 3),
        "accel_mean": a.mean(axis=0).round(3).tolist(),
        "accel_std": acc_std.round(4).tolist(),
        "gyro_bias_rad_s": g.mean(axis=0).round(4).tolist(),
        "gyro_std": gyro_std.round(5).tolist(),
        "flags": [name for bit, name in FLAG_NAMES.items() if flags & bit],
    }
    problems = []
    if not 190 <= rate <= 210:
        problems.append(f"取樣率 {rate:.1f} Hz（應約 200）")
    if lost > 0.01 * len(packets):
        problems.append(f"遺失 {lost} 個封包（> 1%）")
    if dt.max() > 0.02:
        problems.append(f"時間戳最大間隔 {dt.max() * 1e3:.1f} ms（中斷或讀取延誤）")
    if abs(report["gravity_m_s2"] - GRAVITY) > 0.3:
        problems.append(f"重力 {report['gravity_m_s2']} m/s²（應約 9.81；量程設定或校正有問題）")
    if acc_std.max() > 3 * ACCEL_NOISE_EXPECTED:
        problems.append(f"加速度噪聲 {acc_std.max():.3f} m/s²（預設門檻約 {ACCEL_NOISE_EXPECTED:.3f}；車子有在動或馬達振動？）")
    if gyro_std.max() > 5 * GYRO_NOISE_EXPECTED:
        problems.append(f"陀螺儀噪聲 {gyro_std.max():.4f} rad/s（預設門檻約 {GYRO_NOISE_EXPECTED:.4f}）")
    if np.abs(g.mean(axis=0)).max() > math.radians(5):
        problems.append("陀螺儀 bias 超過 5 °/s")
    if flags & 4:
        problems.append("韌體回報 I2C 錯誤")
    report["problems"] = problems
    report["ok"] = not problems
    return report


def sync_report(link: Link) -> dict:
    if not link.rtts:
        return {"ok": False, "error": "沒有收到同步回覆（IP、埠、防火牆？ESP32 開機時序列埠會印出 IP）"}
    rtt = np.array(link.rtts) * 1e3
    # 偏移量的漂移：用往返最短的一半樣本做線性擬合（晶振頻率誤差，ppm）
    times, offsets = np.array(link.offsets).T
    good = rtt <= np.median(rtt)
    drift_ppm = None
    if good.sum() > 10 and np.ptp(times[good]) > 1.0:
        drift_ppm = round(float(np.polyfit(times[good] - times[0], offsets[good], 1)[0]) * 1e6, 1)
    report = {"replies": len(link.rtts), "rtt_ms": {"min": round(float(rtt.min()), 2), "median": round(float(np.median(rtt)), 2),
                                                   "p95": round(float(np.percentile(rtt, 95)), 2)},
              "clock_drift_ppm": drift_ppm}
    problems = []
    if np.median(rtt) > 20:
        problems.append(f"往返時間中位數 {np.median(rtt):.1f} ms（> 20 ms；WiFi 訊號或省電模式）")
    if drift_ppm is not None and abs(drift_ppm) > 100:
        problems.append(f"時鐘漂移 {drift_ppm} ppm（> 100）")
    report["problems"] = problems
    report["ok"] = not problems
    return report


def motor_test(link: Link, duty: float) -> dict:
    steps = [("左輪前進", (duty, 0.0)), ("右輪前進", (0.0, duty)), ("兩輪後退", (-duty, -duty))]
    answers = {}
    for name, cmd in steps:
        input(f"\n按 Enter 開始：{name}（1 秒）")
        link.pump(1.0, cmd=cmd)
        link.pump(0.3, cmd=(0.0, 0.0))
        answers[name] = input(f"{name}：方向正確嗎？[y/n] ").strip().lower() == "y"
    # watchdog：送一次指令後停止送，0.3 秒內應自動停車（看 IMU 封包的旗標）
    link.imu_packets.clear()
    link.pump(0.5, cmd=(duty * 0.5, duty * 0.5))
    link.imu_packets.clear()
    link.pump(0.8)
    stopped = any(p[1] & 1 for p in link.imu_packets)
    return {"directions": answers, "watchdog_stopped": stopped,
            "ok": all(answers.values()) and stopped}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ip", required=True)
    parser.add_argument("--port", type=int, default=9870)
    parser.add_argument("--local-port", type=int, default=9871)
    parser.add_argument("--static-s", type=float, default=10.0, help="IMU 靜止檢查的秒數")
    parser.add_argument("--wheels-lifted", action="store_true", help="輪子已架空，執行馬達方向測試")
    parser.add_argument("--duty", type=float, default=0.4)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    link = Link(args.ip, args.port, args.local_port)
    print(f"連線 {args.ip}:{args.port}，靜止檢查 {args.static_s:.0f} 秒，車子不要動…")
    link.pump(1.0)            # 讓 ESP32 記住主機位址
    link.imu_packets.clear()
    link.pump(args.static_s)
    result = {"sync": sync_report(link), "imu": imu_report(link.imu_packets)}
    if args.wheels_lifted:
        result["motor"] = motor_test(link, args.duty)
    link.command(0.0, 0.0)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.out:
        args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    ok = all(r.get("ok", False) for r in result.values())
    print("\n全部通過" if ok else "\n有項目未通過，見 problems")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
