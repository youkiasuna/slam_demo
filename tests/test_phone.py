import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phone"))
from phone_bridge import ClockSync  # noqa: E402


def test_clock_sync_picks_min_rtt_sample():
    sync = ClockSync()
    true_offset = 1000.0   # host − phone（秒）
    # (手機送出, 手機收到, 去程延遲)：去回程不對稱時，往返越短誤差越小
    for t0, rtt, up in [(0, 80, 70), (500, 10, 5), (1000, 50, 10)]:
        t1 = t0 + rtt
        host = (t0 + up) / 1000 + true_offset
        sync.add(t0, t1, host, now=t0 / 1000)
    assert sync.min_rtt == pytest.approx(0.010)
    assert sync.offset == pytest.approx(true_offset, abs=0.001)
    assert sync.to_host(2000.0) == pytest.approx(2.0 + true_offset, abs=0.001)


def test_clock_sync_window_expires():
    sync = ClockSync(window_s=1.0)
    sync.add(0, 5, 100.0, now=0.0)
    sync.add(0, 50, 200.0, now=2.0)
    assert sync.min_rtt == pytest.approx(0.050)   # 舊的好樣本已過期
