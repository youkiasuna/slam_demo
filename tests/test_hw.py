import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hw.esp32_bridge import (CMD, IMU_HEADER, IMU_SAMPLE, SYNC_REPLY, SYNC_REQ, PingSync,  # noqa: E402
                             parse_imu_packet, wheel_duties)


def test_packet_sizes_match_firmware():
    # 與 firmware/esp32_car/esp32_car.ino 的 #pragma pack(1) struct 一致
    assert (CMD.size, SYNC_REQ.size, SYNC_REPLY.size, IMU_HEADER.size, IMU_SAMPLE.size) == (16, 16, 24, 8, 20)


def test_parse_imu_packet_units():
    data = IMU_HEADER.pack(b"I", 2, 1, 7)
    data += IMU_SAMPLE.pack(1_000_000, 0, 0, 8192, 0, 0, 0)        # 1 g 在 z 軸
    data += IMU_SAMPLE.pack(1_005_000, 0, 0, 0, 0, 0, 6550)        # 100 °/s 繞 z 軸
    seq, flags, samples = parse_imu_packet(data)
    assert (seq, flags, len(samples)) == (7, 1, 2)
    assert samples[0][1][2] == pytest.approx(9.80665)
    assert samples[1][2][2] == pytest.approx(math.radians(100.0))
    with pytest.raises(ValueError):
        parse_imu_packet(data[:-1])


def test_wheel_duties():
    assert wheel_duties(0.0, 0.0, 0.2, 0.5, 0.25) == (0.0, 0.0)
    left, right = wheel_duties(0.25, 0.0, 0.2, 0.5, 0.25)
    assert left == right == pytest.approx(0.25 + 0.75 * 0.5)
    left, right = wheel_duties(0.0, 1.0, 0.2, 0.5, 0.25)        # 原地左轉：左輪後退、右輪前進
    assert left < 0 < right and left == pytest.approx(-right)
    assert wheel_duties(2.0, 0.0, 0.2, 0.5, 0.25) == (1.0, 1.0)


def test_ping_sync_prefers_min_rtt():
    s = PingSync()
    # ESP32 時間 = 主機時間 − 100 s；第二筆往返短，應採用它
    s.add(1000.000, 1000.050, 900.040)    # rtt 50 ms，回覆在去程較晚 → 估計誤差 −15 ms
    s.add(1001.000, 1001.004, 901.002)    # rtt 4 ms
    assert s.offset == pytest.approx(100.0, abs=1e-6)
    assert s.to_host(950.0) == pytest.approx(1050.0, abs=1e-6)
    assert s.min_rtt == pytest.approx(0.004)


def test_selftest_against_fake_esp32():
    """自檢程式對假的 ESP32 跑一輪：同步、IMU 統計都應通過，漂移估計接近設定值。"""
    import socket

    from hw.esp32_selftest import Link, imu_report, sync_report
    from hw.fake_esp32 import FakeEsp32

    def free_port():
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        return port

    fake = FakeEsp32(port=free_port(), drift_ppm=50.0).start()
    try:
        link = Link("127.0.0.1", fake.sock.getsockname()[1], free_port())
        link.pump(0.3)
        link.imu_packets.clear()
        link.pump(2.5, ping_hz=20.0)
        imu, sync = imu_report(link.imu_packets), sync_report(link)
    finally:
        fake.stop()
    assert imu["ok"], imu["problems"]
    assert 190 <= imu["rate_hz"] <= 210
    assert imu["gravity_m_s2"] == pytest.approx(9.81, abs=0.05)
    assert "watchdog 停車" in imu["flags"]
    assert sync["ok"], sync["problems"]
    # offset = 主機 − ESP32；ESP32 快 50 ppm → 斜率約 −50 ppm（本機往返很短，容許較大誤差）
    assert sync["clock_drift_ppm"] == pytest.approx(-50.0, abs=30.0)
