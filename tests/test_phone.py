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


class _Pub:
    def __init__(self):
        self.msgs = []

    def publish(self, msg):
        self.msgs.append(msg)


class _Log:
    def __init__(self):
        self.lines = []

    def info(self, s):
        self.lines.append(s)

    warn = info


class _Node:
    def __init__(self):
        self.log = _Log()

    def create_publisher(self, *args):
        return _Pub()

    def get_logger(self):
        return self.log


def _frame(t_ms: float, width: int, height: int) -> bytes:
    import struct
    import cv2
    import numpy as np
    ok, jpg = cv2.imencode(".jpg", np.zeros((height, width, 3), np.uint8))
    return struct.pack("<dII", t_ms, width, height) + jpg.tobytes()


def _synced_bridge(**kw):
    from phone_bridge import PhoneBridge
    bridge = PhoneBridge(_Node(), {"hfov_deg_guess": 66.0}, **kw)
    bridge.sync.add(0, 2, 1000.0, now=0.0)
    return bridge


def test_frames_with_other_size_dropped():
    # 沒給 --expect-size：第一張決定大小，手機轉成直的（寬高對調）之後的影像丟掉
    bridge = _synced_bridge()
    bridge.on_frame(_frame(100, 64, 48))
    bridge.on_frame(_frame(200, 48, 64))
    bridge.on_frame(_frame(300, 64, 48))
    assert bridge.stats["frames"] == 2 and bridge.stats["wrong_size"] == 1
    # 給了 --expect-size：第一張不對也丟
    bridge = _synced_bridge(expect_size=(64, 48))
    bridge.on_frame(_frame(100, 48, 64))
    assert bridge.stats["frames"] == 0 and bridge.stats["wrong_size"] == 1


def test_admit_one_phone_at_a_time():
    from phone_bridge import PhoneBridge
    bridge = PhoneBridge(_Node(), {})
    assert bridge.admit("192.168.50.52") == "new"
    bridge.active = (object(), "192.168.50.52")
    assert bridge.admit("192.168.50.52") == "replace"
    assert bridge.admit("192.168.50.98") == "reject"


def test_websocket_rejects_second_phone_and_resyncs_on_reconnect():
    import asyncio
    import json
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    from phone_bridge import PhoneBridge

    async def run():
        bridge = PhoneBridge(_Node(), {})
        app = web.Application()
        app.router.add_get("/ws", bridge.websocket)
        async with TestClient(TestServer(app)) as client:
            ws1 = await client.ws_connect("/ws")
            await ws1.send_str(json.dumps({"type": "sync", "t0": 0, "t1": 2, "ts": 1000.0}))
            await asyncio.sleep(0.05)
            assert bridge.sync.ready
            # 同一個 IP 重連：取代舊連線、時鐘重新同步
            ws2 = await client.ws_connect("/ws")
            await asyncio.sleep(0.05)
            assert ws1.closed or (await ws1.receive()).type.name in ("CLOSE", "CLOSED", "CLOSING")
            assert not bridge.sync.ready and bridge.active is not None
            # 別的 IP 已經連著：拒絕並告訴網頁
            real_ip = bridge.active[1]
            bridge.active = (bridge.active[0], "10.0.0.9")
            ws3 = await client.ws_connect("/ws")
            msg = await ws3.receive()
            assert json.loads(msg.data) == {"type": "busy", "active": "10.0.0.9"}
            assert bridge.stats["rejected"] == 1
            bridge.active = (bridge.active[0], real_ip)
            await ws2.close()
            await asyncio.sleep(0.05)
            assert bridge.active is None

    asyncio.run(run())


def test_websocket_logs_camera_report():
    """網頁回報的相機能力 / 鏡頭列表 / 時間來源（079）記到日誌，不影響其他訊息。"""
    import asyncio
    import json
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    from phone_bridge import PhoneBridge

    async def run():
        node = _Node()
        bridge = PhoneBridge(node, {})
        app = web.Application()
        app.router.add_get("/ws", bridge.websocket)
        async with TestClient(TestServer(app)) as client:
            ws = await client.ws_connect("/ws")
            await ws.send_str(json.dumps({"type": "camera", "capabilities": {"focusMode": ["continuous", "manual"]},
                                          "cameras": ["後置相機", "後置超廣角相機"]}))
            await ws.send_str(json.dumps({"type": "camera", "timeSource": "captureTime"}))
            await asyncio.sleep(0.05)
            await ws.close()
        lines = [s for s in node.log.lines if s.startswith("手機相機：")]
        assert len(lines) == 2 and "後置超廣角相機" in lines[0] and "captureTime" in lines[1]

    asyncio.run(run())


def test_report_loop_includes_phone_side_stats():
    """網頁每秒的 camera_stats（079）：report_loop 印最差的編碼時間、緩衝與跳過總數，印完清空。"""
    import asyncio
    from phone_bridge import PhoneBridge, report_loop

    async def run():
        node = _Node()
        bridge = PhoneBridge(node, {})
        bridge.stats["frames"] = 0
        task = asyncio.create_task(report_loop(bridge, period=0.05))
        await asyncio.sleep(0)                      # 讓 report_loop 先記下起始的張數
        bridge.cam_stats += [{"enc_ms_max": 12, "buf_max_kb": 40, "skipped": 0, "kb_per_s": 700, "send_mode": "all", "jpeg_q": 0.85},
                             {"enc_ms_max": 30, "buf_max_kb": 600, "skipped": 3, "kb_per_s": 650, "send_mode": "all", "jpeg_q": 0.85}]
        bridge.stats["frames"] = 10
        await asyncio.sleep(0.08)
        task.cancel()
        line = next(s for s in node.log.lines if s.startswith("影像"))
        assert "編碼最大 30 ms" in line and "緩衝最大 600 KB" in line and "跳過 3 張" in line
        assert bridge.cam_stats == []

    asyncio.run(run())


def test_lens_mismatch():
    """內參檔的 lens 和網頁實際開的鏡頭不同時要警告；沒寫 lens 或舊網頁沒回報時不檢查（123）。"""
    from phone.phone_bridge import lens_mismatch

    cfg = {"lens": ["後置雙廣角相機", "Back Dual Wide Camera"]}
    assert lens_mismatch(cfg, "後置雙廣角相機") is None
    assert lens_mismatch(cfg, "Back Dual Wide Camera ") is None
    assert "後置超廣角相機" in lens_mismatch(cfg, "後置超廣角相機")
    assert lens_mismatch({"lens": "後置相機"}, "後置相機") is None
    assert lens_mismatch({"lens": "後置相機"}, "後置雙廣角相機") is not None
    assert lens_mismatch({}, "後置超廣角相機") is None
    assert lens_mismatch(cfg, None) is None
