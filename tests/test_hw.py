import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hw.esp32_bridge import (CMD, IMU_HEADER, IMU_SAMPLE, SYNC_REPLY, SYNC_REQ, WHEEL, PingSync,  # noqa: E402
                             TickSpeed, apply, imu_matrix, parse_axes, parse_imu_packet, remap, rpy_matrix,
                             wheel_duties)


def test_packet_sizes_match_firmware():
    # 與 firmware/esp32_car/esp32_car.ino 的 #pragma pack(1) struct 一致
    assert (CMD.size, SYNC_REQ.size, SYNC_REPLY.size, IMU_HEADER.size, IMU_SAMPLE.size, WHEEL.size) == (16, 16, 24, 8, 20, 24)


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


def test_imu_axes_remap():
    """MPU6050 晶片軸 → 車身軸：晶片 x 朝左、y 朝後時給 "-y,x,z"，車身 x（前）= −晶片 y。左手座標要報錯。"""
    assert remap((1.0, 2.0, 3.0), parse_axes("x,y,z")) == (1.0, 2.0, 3.0)
    assert remap((1.0, 2.0, 3.0), parse_axes("-y,x,z")) == (-2.0, 1.0, 3.0)
    assert remap((0.0, 0.0, 9.8), parse_axes("x,-y,-z")) == (0.0, -0.0, -9.8)   # 晶片倒裝：重力變成 −z（呼叫端要知道）
    for bad in ("-y,-x,z", "x,x,z", "x,y", "x,y,w"):
        with pytest.raises(ValueError):
            parse_axes(bad)


def test_tick_speed_matches_sim_encoder():
    """模擬編碼器（tools/wheel_encoder.py）直接用實車的 TickSpeed；等速時速度對、時間戳在視窗中點、左右相反為 0。"""
    sys.path.insert(0, str(ROOT / "tools"))
    import wheel_encoder as we
    assert we.TickSpeed.add.__code__.co_filename == TickSpeed.add.__code__.co_filename   # 同一個檔案（模組名稱不同）
    ts = TickSpeed(1320, 0.0325, window_s=0.1, period_s=0.02)
    outs = [ts.add(0.01 * k, 10 * k, 10 * k) for k in range(40)]
    t_mid, v = [o for o in outs if o is not None][-1]
    assert v == pytest.approx(100 / 1320 * 2 * math.pi * 0.0325 / 0.1)
    assert t_mid == pytest.approx(0.39 - 0.05)
    spin = TickSpeed(1320, 0.0325)
    assert [o for o in (spin.add(0.01 * k, 10 * k, -10 * k) for k in range(20)) if o][-1][1] == pytest.approx(0.0)


def test_fake_esp32_wheel_packets():
    """假 ESP32 加 --wheels：收到前進指令後送的 'W' 封包脈衝數遞增。"""
    import socket
    import time

    from hw.fake_esp32 import FakeEsp32
    fake = FakeEsp32(port=0, wheels=True).start()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    sock.settimeout(0.05)
    seen = []
    try:
        end = time.time() + 1.0
        while time.time() < end:
            sock.sendto(CMD.pack(b"C", 1, 0.5, 0.5), fake.sock.getsockname())
            try:
                data, _ = sock.recvfrom(2048)
            except socket.timeout:
                continue
            if data[:1] == b"W":
                seen.append(WHEEL.unpack(data)[3:])
    finally:
        fake.stop()
    assert len(seen) >= 10
    assert seen[-1][0] > seen[0][0] > -1 and seen[-1][1] > seen[0][1]


def test_teleop_deadman_and_axes():
    """鍵盤遙控：w 前進、再按 a 同時左轉；放開超過 deadman 自動停；空白鍵立刻停；調速度有上下限。"""
    from hw.teleop_key import TeleopState
    s = TeleopState(0.25, 0.8, deadman_s=0.6)
    s.key("w", 0.0)
    s.key("a", 0.1)
    assert s.command(0.2) == (0.25, 0.8)
    assert s.command(0.65) == (0.0, 0.8)       # w 已超過 0.6 s 沒按
    assert s.command(0.75) == (0.0, 0.0)
    s.key("\x1b[A", 1.0)                       # 方向鍵上
    s.key(" ", 1.1)
    assert s.command(1.2) == (0.0, 0.0)
    for _ in range(20):
        s.key("x", 2.0)
    assert s.max_v == pytest.approx(0.5)


def test_teleop_web_clamp_and_deadman():
    """網頁遙控：速度限制在最高值內，deadman 內沒有新指令就停。"""
    from hw.teleop_web import DriveState
    s = DriveState(0.25, 0.8, deadman_s=0.5)
    s.set(1.0, -2.0, 0.0)
    assert s.command(0.1) == (0.25, -0.8)
    assert s.command(0.6) == (0.0, 0.0)


class _Pub:
    def __init__(self):
        self.msgs = []

    def publish(self, m):
        self.msgs.append((m.linear.x, m.angular.z) if hasattr(m, "linear") else m.data)


class _Log:
    def info(self, s):
        pass

    warn = info


class _Cancel:
    def __init__(self, ready=True):
        self.calls, self.ready = 0, ready

    def service_is_ready(self):
        return self.ready

    def call_async(self, req):
        self.calls += 1


class _TeleopNode:
    """hw/teleop_web.TeleopWeb 用的假 ROS 節點：/cmd_vel 進 pub、/auto_drive/enable 進 enable。"""

    def __init__(self, nav_ready=True):
        self.pub, self.enable = _Pub(), _Pub()
        self.cancel = _Cancel(nav_ready)

    def create_publisher(self, typ, topic, qos):
        return self.enable if topic == "/auto_drive/enable" else self.pub

    def create_client(self, *a):
        return self.cancel

    def create_subscription(self, *a):
        pass

    def get_logger(self):
        return _Log()


def test_teleop_web_one_driver_and_stop_on_disconnect():
    """網頁遙控的 WebSocket：收到指令就發布；別的 IP 正在開時拒絕；網頁斷線立刻發布 0。"""
    import asyncio
    import json
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    from hw.teleop_web import TeleopWeb

    async def run():
        import time
        node = _TeleopNode()
        t = TeleopWeb(node, "/cmd_vel", 0.25, 0.8)
        assert t.publish(time.monotonic()) is None and node.pub.msgs == []   # 沒在遙控：不發布（不跟 Nav2 搶，072）
        app = web.Application()
        app.router.add_get("/ws", t.websocket)
        async with TestClient(TestServer(app)) as client:
            ws = await client.ws_connect("/ws")
            hello = json.loads((await ws.receive()).data)
            assert hello["type"] == "hello" and hello["max_v"] == 0.25
            await ws.send_str(json.dumps({"type": "cmd", "v": 0.1, "w": 0.3}))
            info = json.loads((await ws.receive()).data)
            assert info["type"] == "info" and node.cancel.calls == 1          # 推搖桿：取消導航目標
            assert t.publish(time.monotonic()) == (0.1, 0.3)
            now = time.monotonic()
            t.state.stop()
            assert t.publish(now + 0.5) == (0.0, 0.0)                          # 放開後 1 秒內繼續送 0
            assert t.publish(now + 1.5) is None                                # 之後不發布
            real_ip = t.active[1]
            t.active = (t.active[0], "10.0.0.9")         # 假裝別台裝置正在開
            ws2 = await client.ws_connect("/ws")
            assert json.loads((await ws2.receive()).data) == {"type": "busy", "active": "10.0.0.9"}
            t.active = (t.active[0], real_ip)
            await ws.close()
            await asyncio.sleep(0.05)
            assert t.active is None and node.pub.msgs[-1] == (0.0, 0.0)

    asyncio.run(run())


def test_teleop_web_auto_drive_toggle():
    """自動駕駛開關（073）：按開始 → 發布 enable true、遙控停止發布 /cmd_vel；推搖桿 → 立刻 false、改回手動；
    自動駕駛回報時間到 → 按鈕改回開始；網頁斷線 → false。"""
    import asyncio
    import json
    import time
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    from hw.teleop_web import TeleopWeb

    async def recv_until(ws, typ):
        while True:
            m = json.loads((await asyncio.wait_for(ws.receive(), 2.0)).data)
            if m["type"] == typ:
                return m

    async def run():
        node = _TeleopNode(nav_ready=False)
        t = TeleopWeb(node, "/cmd_vel", 0.25, 0.8, preview_hz=0)
        app = web.Application()
        app.router.add_get("/ws", t.websocket)
        async with TestClient(TestServer(app)) as client:
            ws = await client.ws_connect("/ws")
            await recv_until(ws, "hello")
            await ws.send_str(json.dumps({"type": "cmd", "v": 0.1, "w": 0.0}))
            await asyncio.sleep(0.05)
            assert t.publish(time.monotonic()) == (0.1, 0.0)
            await ws.send_str(json.dumps({"type": "auto", "on": True}))
            assert (await recv_until(ws, "auto_state"))["on"] is True
            assert t.auto and node.enable.msgs[-1] is True
            assert t.publish(time.monotonic()) is None                 # 不送放開後的 0，不跟自動駕駛搶
            await ws.send_str(json.dumps({"type": "cmd", "v": 0.0, "w": 0.4}))
            assert (await recv_until(ws, "auto_state"))["on"] is False  # 推搖桿：手動接手
            assert not t.auto and node.enable.msgs[-1] is False
            assert "手動接手" in (await recv_until(ws, "info"))["text"]
            await ws.send_str(json.dumps({"type": "auto", "on": True}))
            await recv_until(ws, "auto_state")
            loop = asyncio.create_task(t.auto_status_loop(rate_hz=50))
            t.auto_status, t.auto_status_t = json.dumps({"state": "done"}), time.monotonic() + 1
            st = await recv_until(ws, "auto_status")
            assert st["status"]["state"] == "done"
            assert (await recv_until(ws, "auto_state"))["on"] is False  # 時間到：按鈕恢復
            loop.cancel()
            await ws.send_str(json.dumps({"type": "auto", "on": True}))
            await recv_until(ws, "auto_state")
            await ws.close()
            await asyncio.sleep(0.05)
            assert not t.auto and node.enable.msgs[-1] is False         # 斷線：關掉

    asyncio.run(run())


def test_imu_mount_angle_compensation():
    """晶片歪著裝（072）：imu_rpy_deg 把換軸後的量測轉回車身方向；rpy 0 時和只換軸相同；矩陣和 tools/frames.rot_rpy 一致。"""
    import numpy as np
    sys.path.insert(0, str(ROOT / "tools"))
    import frames
    rpy = (-1.97, 14.27, 0.0)
    assert np.allclose(rpy_matrix(rpy), frames.rot_rpy(*(math.radians(v) for v in rpy)))
    g = 9.80665
    up_chip = np.array(rpy_matrix(rpy)).T @ [0, 0, g]          # 靜止時晶片量到的「上」：Rᵀ·ẑ
    assert up_chip[0] == pytest.approx(-g * math.sin(math.radians(14.27)))   # X 箭頭那端朝下 → x 讀到負的
    assert apply(imu_matrix("x,y,z", rpy), up_chip) == pytest.approx((0.0, 0.0, g), abs=1e-9)
    v = (1.0, 2.0, 3.0)
    assert apply(imu_matrix("-y,x,z"), v) == pytest.approx(remap(v, parse_axes("-y,x,z")))
    # 換軸再轉：晶片 x 朝左裝、又往前低 10°
    m = imu_matrix("-y,x,z", (0.0, 10.0, 0.0))
    body = np.array(rpy_matrix((0.0, 10.0, 0.0))).T @ [0, 0, g]       # 換軸後座標下的「上」
    chip = np.zeros(3)                                               # 反推晶片原始讀值：remap(chip) = body
    for row, (i, sign) in enumerate(parse_axes("-y,x,z")):
        chip[i] = sign * body[row]
    assert apply(m, chip) == pytest.approx((0.0, 0.0, g), abs=1e-9)


def test_imu_tilt_pair_cancels_floor_slope():
    """hw/calib_imu.py tilt（072）：同一個位置原地轉 180° 兩次，地面斜度正負相反，平均 = 晶片安裝角度；沒有靜止的不算。"""
    import numpy as np
    from hw.calib_imu import combine_pair, still_summary, tilt_from_up
    g = 9.80665

    def up_for(roll, pitch):
        return np.array(rpy_matrix((roll, pitch, 0.0))).T @ [0, 0, g]
    assert tilt_from_up(up_for(-1.97, 14.27)) == pytest.approx((-1.97, 14.27), abs=1e-6)
    mount, floor = (-1.5, 14.0), (1.2, -2.0)
    rng = np.random.default_rng(0)
    meas = []
    for sign in (1, -1):                                  # 轉 180°：地面斜度在車身座標正負相反
        up = up_for(mount[0] + sign * floor[0], mount[1] + sign * floor[1])
        a = up + rng.normal(0, 0.015, (1000, 3))
        w = rng.normal(0, 0.0007, (1000, 3))
        meas.append(still_summary(a, w, 200.0))
    assert all(m["still"] for m in meas)
    pair = combine_pair(*meas)
    assert pair["mount_roll_pitch_deg"] == pytest.approx(list(mount), abs=0.1)
    assert pair["floor_roll_pitch_deg"] == pytest.approx(list(floor), abs=0.1)
    shaky = still_summary(up_for(0, 0) + rng.normal(0, 0.5, (1000, 3)), rng.normal(0, 0.05, (1000, 3)), 200.0)
    assert not shaky["still"]


def test_car_manifest_matches_urdf_and_openvins(tmp_path):
    """實車清單（hw/make_car_manifest.py）：URDF 的相機光學座標和 tools/frames.py 算的（OpenVINS 的 T_imu_cam 用它）一致；
    手機有校正時內參是去畸變後的；出發點是原點。"""
    import math
    import xml.etree.ElementTree as ET

    import numpy as np
    import yaml
    sys.path.insert(0, str(ROOT / "tools"))
    import frames
    from hw.make_car_manifest import build_manifest, urdf
    car = yaml.safe_load((ROOT / "hw" / "car.yaml").read_text(encoding="utf-8"))
    car["camera"]["rpy_in_base_deg"] = [3.0, 12.0, -5.0]
    calib = {"width": 640, "height": 480, "fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0, "distortion": [-0.2, 0.05, 0, 0, 0]}
    (tmp_path / "cam.yaml").write_text(yaml.safe_dump(calib))
    car["camera"]["calibration"] = "cam.yaml"
    m = build_manifest(car, root=tmp_path)
    assert m["camera_calibrated"] and m["start_xy_yaw"] == [0.0, 0.0, 0.0]
    assert m["camera"]["fx"] != 500.0                       # 去畸變後的內參
    joints = {j.get("name"): j for j in ET.fromstring(urdf(m)).findall("joint")}

    def tf(name):
        o = joints[name].find("origin")
        t = np.eye(4)
        t[:3, :3] = frames.rot_rpy(*map(float, o.get("rpy").split()))
        t[:3, 3] = list(map(float, o.get("xyz").split()))
        return t
    t_base_opt = tf("camera_joint") @ tf("camera_optical_joint")
    assert np.allclose(t_base_opt, frames.t_base_camera(m), atol=1e-5)
    assert np.allclose(tf("imu_joint"), frames.t_base_imu(m))
    # 晶片安裝角度在 esp32_bridge 轉掉，URDF 的 imu_joint 仍是 rpy 0（072）
    car["imu"]["rpy_in_base_deg"] = [-2.0, 14.0, 0.0]
    m2 = build_manifest(car, root=tmp_path)
    assert m2["imu"]["rpy_in_base_deg"] == [-2.0, 14.0, 0.0]
    o = {j.get("name"): j for j in ET.fromstring(urdf(m2)).findall("joint")}["imu_joint"].find("origin")
    assert list(map(float, o.get("rpy").split())) == [0.0, 0.0, 0.0]
    assert math.degrees(m["camera"]["horizontal_fov_rad"]) > 50


def test_cmd_passthrough_hints():
    """GUARD=0 的轉送（072）：小線速度 + 轉彎送原地轉提示（馬達 duty 下限讓它變成原地轉）；動過之後停 0.5 s 送靜止提示；開頭靜止不送。"""
    from nav.cmd_passthrough import HintState
    h = HintState()
    assert h.tick(0.0) == (False, False) and h.tick(1.0) == (False, False)   # 開頭靜止：不送靜止提示
    h.on_cmd(0.03, -0.2, 1.0)
    assert h.tick(1.05) == (True, False)                                     # v 0.03、w −0.2：原地轉
    h.on_cmd(0.2, 0.4, 1.1)
    assert h.tick(1.15) == (False, False)                                    # 弧線：不送
    h.on_cmd(0.0, 0.0, 1.2)
    assert h.tick(1.25) == (False, False) and h.tick(1.6) == (False, False)  # 剛停：還沒滿 0.5 s
    assert h.tick(1.8) == (False, True)                                      # 停滿 0.5 s
    h.on_cmd(0.0, 0.5, 2.0)
    assert h.tick(2.05) == (True, False)
    assert h.tick(2.5) == (False, False)                                     # 指令過期（上游不再發布）→ 當作 0，重新計時
    assert h.tick(3.1) == (False, True)


def test_yaw_feedback_straightens_and_learns_bias():
    """轉速回授（073）：停著學陀螺儀零點；簡化的車（實際轉速 = 偏轉 + 修正後的指令）走走停停：
    積分停車時保留，偏轉逐段變小；轉彎時不累積；原地轉不介入。"""
    import numpy as np
    from hw.esp32_bridge import YawFeedback
    y = YawFeedback()
    bias, drift = -0.012, 0.0099          # space_s2b：往左偏 +0.0099 rad/s
    t, w_out = 0.0, 0.0
    def run(seconds, v, w):
        nonlocal t, w_out
        rates = []
        for _ in range(int(seconds / 0.005)):
            t += 0.005
            actual = (drift + w_out) if abs(v) >= 0.05 else 0.0      # 簡化：轉速跟著修正後的指令
            y.add_gyro(t, bias + actual)
            if abs(t * 20 - round(t * 20)) < 1e-6:     # 20 Hz 送指令
                w_out = y.command(v, w, t)
            rates.append(actual - w)
        return np.array(rates)
    run(1.5, 0.0, 0.0)
    assert y.bias_ready and y.bias == pytest.approx(bias, abs=1e-4)
    errs = []
    for _ in range(5):                     # 5 段直走 4 s、中間停 2 s
        r = run(4.0, 0.25, 0.0)
        errs.append(abs(r[-200:].mean()))  # 每段最後 1 s 的偏轉
        run(2.0, 0.0, 0.0)
    assert errs[-1] < 0.002 and errs[-1] < errs[0]            # 偏轉收斂到 0.1°/s 以下
    integ_before = y.integ_fwd
    assert integ_before < 0                                   # 學到往右修，停車後保留
    run(1.0, 0.25, 0.5)                                       # 邊走邊轉：積分不變
    assert y.integ_fwd == pytest.approx(integ_before)
    assert y.command(0.0, 0.5, t + 0.05) == 0.5               # 原地轉不介入


def test_yaw_feedback_settles_after_turn():
    """074：原地轉後改直走，0.4 s 內陀螺儀還是轉彎的轉速，不修正（不然會往反方向倒轉）；之後照常修正。"""
    from hw.esp32_bridge import YawFeedback
    fb = YawFeedback(kp=0.8, ki=3.0, settle_s=0.4)
    fb.bias_ready = True
    t = 0.0
    for _ in range(40):                       # 原地轉 1 s：陀螺儀 +1.1 rad/s
        t += 0.025
        fb.add_gyro(t, 1.1)
        assert fb.command(0.0, 0.5, t) == 0.5
    for _ in range(12):                       # 改直走 0.3 s，殘留轉速還在
        t += 0.025
        fb.add_gyro(t, 1.1)
        assert fb.command(0.15, 0.0, t) == 0.0
    assert fb.integ_fwd == 0.0
    for _ in range(8):
        t += 0.025
        fb.add_gyro(t, 0.05)
    assert fb.command(0.15, 0.0, t) < 0       # 0.4 s 後：照常修正往左偏的 0.05 rad/s


def test_nav_dashboard_grid_goal_and_downsample():
    """儀表板（101）：佔據格轉灰階（未知 205、空地 255、障礙 0，第一列是 y 最大）；目標朝向從車子指向目標；路線取樣。"""
    import math
    from hw.nav_dashboard import downsample, goal_yaw, grid_to_gray
    img = grid_to_gray([-1, 0, 100, 50, 0, -1], 3, 2)   # 第 0 列（y 最小）：未知、空地、障礙
    assert img.shape == (2, 3)
    assert img[1].tolist() == [205, 255, 0]           # 翻轉後在最下面
    assert img[0].tolist() == [128, 255, 205]
    assert goal_yaw(None, (1.0, 1.0)) == 0.0
    assert math.isclose(goal_yaw((0.0, 0.0), (0.0, 2.0)), math.pi / 2)
    pts = [(i, 0) for i in range(1000)]
    d = downsample(pts, 200)
    assert len(d) == 200 and d[0] == pts[0] and d[-1] == pts[-1]
    assert downsample(pts[:5]) == pts[:5]


def test_teleop_web_dashboard_goal_and_command():
    """網頁點目標 → dashboard.send_goal（回傳的文字轉給網頁）；流程按鈕 → dashboard.command。"""
    import asyncio
    import json
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    from hw.teleop_web import TeleopWeb

    class FakeDash:
        phase, grid_seq = "mapping", 0
        def __init__(self):
            self.goals, self.cmds = [], []
        def send_goal(self, x, y):
            self.goals.append((x, y)); return "已送出目標"
        def command(self, c):
            self.cmds.append(c); return "已送出「建圖圈完成」"

    async def run():
        dash = FakeDash()
        t = TeleopWeb(_TeleopNode(), "/cmd_vel", 0.25, 0.8, dashboard=dash)
        app = web.Application()
        app.router.add_get("/ws", t.websocket)
        async with TestClient(TestServer(app)) as client:
            ws = await client.ws_connect("/ws")
            assert json.loads((await ws.receive()).data)["dashboard"] is True
            await ws.send_str(json.dumps({"type": "goal", "x": 1.5, "y": -0.5}))
            info = json.loads((await ws.receive()).data)
            assert dash.goals == [(1.5, -0.5)] and info["text"] == "已送出目標"
            await ws.send_str(json.dumps({"type": "app_cmd", "cmd": "finish_lap"}))
            json.loads((await ws.receive()).data)
            assert dash.cmds == ["finish_lap"]
            await ws.close()

    asyncio.run(run())


def test_nav_dashboard_goal_gate_and_path_length():
    """websim 12-09：導航階段之前送的目標沒有程式收，直接擋下並說明；路線剩餘長度。"""
    import math
    from hw.nav_dashboard import GOAL_STATUS, NavDashboard, goal_allowed, path_length
    assert goal_allowed(None) and goal_allowed("navigating")
    assert not goal_allowed("exploring") and not goal_allowed("mapping")
    assert math.isclose(path_length([(0, 0), (3, 4), (3, 5)]), 6.0) and path_length([]) == 0.0
    assert GOAL_STATUS[4] == "已到達" and GOAL_STATUS[6].startswith("失敗")
    d = NavDashboard.__new__(NavDashboard)        # 不建 ROS 節點，只測擋下的分支
    d.phase = "exploring"
    assert "進入導航階段後" in d.send_goal(1.0, 2.0)


def test_start_offset_distance_and_heading():
    import math
    from hw.nav_dashboard import start_offset
    assert start_offset(None, (0, 0, 0)) is None and start_offset((0, 0, 0), None) is None
    d, a = start_offset((3.0, 4.0, math.radians(170)), (0.0, 0.0, math.radians(-170)))
    assert math.isclose(d, 5.0) and math.isclose(a, 20.0, abs_tol=1e-6)   # 跨 ±180° 取小的那邊


def test_costmap_to_bgra_colors():
    """會撞（253–254）紅、膨脹區橘且越近越不透明、空地與未知透明；上下翻轉同地圖。"""
    from hw.nav_dashboard import costmap_to_bgra
    img = costmap_to_bgra([0, 254, 253, 100, 10, -1], 3, 2)   # 第 0 列（y 最小）：0、254、253
    assert img.shape == (2, 3, 4)
    assert img[1, 0, 3] == 0 and tuple(img[1, 1]) == (40, 40, 220, 150) and tuple(img[1, 2]) == (40, 40, 220, 150)
    assert img[0, 0, 3] > img[0, 1, 3] > 0 and img[0, 2, 3] == 0       # 100 比 10 不透明；−1 透明


def test_footprint_clearance_from_local_costmap():
    """車身矩形（半長 0.21、半寬 0.16）到致命格的距離；車子轉 90° 後側邊變前方。"""
    import math
    from hw.nav_dashboard import footprint_clearance
    w = h = 60
    data = [0] * (w * h)
    col, row = 40, 30                       # 格子中心 (−1.5 + 40.5·0.05, −1.5 + 30.5·0.05) = (0.525, 0.025)
    data[row * w + col] = 100
    d = footprint_clearance(data, w, h, 0.05, (-1.5, -1.5), (0.0, 0.0, 0.0))
    assert math.isclose(d, 0.525 - 0.21, abs_tol=1e-6)
    d90 = footprint_clearance(data, w, h, 0.05, (-1.5, -1.5), (0.0, 0.0, math.pi / 2))
    assert math.isclose(d90, 0.525 - 0.16, abs_tol=1e-6)
    assert footprint_clearance(data, w, h, 0.05, (-1.5, -1.5), (0.5, 0.0, 0.0)) < 0   # 在車身裡
    assert footprint_clearance([0] * (w * h), w, h, 0.05, (-1.5, -1.5), (0.0, 0.0, 0.0)) is None


def test_teleop_web_cancels_nav_once_per_takeover():
    """websim 12-09：一直推搖桿時每秒取消一次（連送 97 次）→ 只在停著 → 開始推時取消一次。"""
    import asyncio
    import json
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    from hw.teleop_web import TeleopWeb

    async def run():
        node = _TeleopNode()
        t = TeleopWeb(node, "/cmd_vel", 0.25, 0.8)
        t.CANCEL_EVERY_S = 0.0
        app = web.Application()
        app.router.add_get("/ws", t.websocket)
        async with TestClient(TestServer(app)) as client:
            ws = await client.ws_connect("/ws")
            await ws.receive()                     # hello
            for _ in range(5):
                await ws.send_str(json.dumps({"type": "cmd", "v": 0.1, "w": 0.0}))
                await asyncio.sleep(0.02)
            assert node.cancel.calls == 1
            await ws.send_str(json.dumps({"type": "cmd", "v": 0.0, "w": 0.0}))   # 放開
            await ws.send_str(json.dumps({"type": "cmd", "v": 0.0, "w": 0.3}))   # 再推
            await asyncio.sleep(0.05)
            assert node.cancel.calls == 2
            await ws.close()

    asyncio.run(run())


def test_app_phase_read_phase(tmp_path):
    from tools.app_phase import read_phase
    p = tmp_path / "phase"
    assert read_phase(p) is None
    p.write_text("mapping\n")
    assert read_phase(p) == "mapping"
    p.write_text("")
    assert read_phase(p) is None


def test_stall_boost():
    """127：有指令但沒動才加力；車動了歸零；推不動最多試 max_tries 次。"""
    from esp32_bridge import StallBoost, boost_duty

    b = StallBoost()
    run = lambda t0, t1, v, v_meas, w_meas=0.0: [b.update(v, 0.0, v_meas, w_meas, t0 + i * 0.05)
                                                 for i in range(int(round((t1 - t0) / 0.05)))]
    assert max(run(0.0, 0.45, 0.1, 0.0)) == 0.0            # 起步的等待時間內不加
    assert max(run(0.45, 1.5, 0.1, 0.0)) == 1.0            # 一直沒動 → 升到 1
    assert b.update(0.1, 0.0, 0.15, 0.0, 1.55) == 0.0      # 動了 → 歸零
    assert b.tries == 0
    out = run(2.0, 12.0, 0.1, 0.0)                         # 一直推不動：3 次後停用
    assert b.tries == 3 and max(out[-60:]) == 0.0
    assert max(run(12.0, 14.0, 0.1, None)) == 0.0          # 前進但沒有速度資料 → 不加
    assert max(run(14.0, 16.0, 0.0, 0.0)) == 0.0           # 沒有指令
    b = StallBoost()                                       # 原地轉：只看陀螺儀
    assert max(b.update(0.0, 0.6, None, 0.0, i * 0.05) for i in range(30)) == 1.0
    assert b.update(0.0, 0.6, None, 0.5, 2.0) == 0.0
    assert boost_duty(0.8, 1.0) == 1.0 and abs(boost_duty(-0.8, 0.5) + 0.9) < 1e-9 and boost_duty(0.0, 1.0) == 0.0


def test_auto_drive_only_while_mapping():
    """143：有流程狀態時只有建圖圈能開自動駕駛，避免和 Nav2 搶車。"""
    from types import SimpleNamespace

    from hw.teleop_web import TeleopWeb

    t = TeleopWeb.__new__(TeleopWeb)
    for phase, ok in ((None, True), ("mapping", True), ("review", False), ("navigating", False), ("exploring", False)):
        t.dashboard = SimpleNamespace(phase=phase)
        assert t.auto_allowed() is ok
    t.dashboard = None
    assert t.auto_allowed()


def test_teleop_web_depth_jpeg_colors():
    """深度上色（156）：近的偏紅、遠的偏藍、無效是黑色。"""
    import cv2
    import numpy as np
    from types import SimpleNamespace
    from hw.teleop_web import depth_jpeg

    d = np.zeros((240, 320), np.float32)
    d[:, :100], d[:, 100:200], d[:, 200:] = 0.3, 3.9, np.nan
    img = cv2.imdecode(np.frombuffer(depth_jpeg(SimpleNamespace(data=d.tobytes(), height=240, width=320)), np.uint8), 1)
    b, _, r = img[120, 50]
    assert r > b
    b, _, r = img[120, 150]
    assert b > r
    assert img[120, 270].max() < 20
