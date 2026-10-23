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
