"""地板自我校正鏡頭角度（tools/floor_calib.py，078）：用已知 roll / pitch / yaw 合成地板畫面 + 陀螺儀，從錯的初值找回來。"""

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from floor_calib import calibrate, track_pairs, write_car_yaml  # noqa: E402
from floor_odom import FloorGeometry  # noqa: E402
from test_floor_odom import render  # noqa: E402

CAM = (0.195, 0.065)


def drive():
    """(秒, v, ω) 段落 → 15 Hz 的車身位姿與 200 Hz 的真實轉速。"""
    plan = [(1.0, 0, 0), (3.0, 0.2, 0), (0.5, 0, 0), (3.0, -0.2, 0), (0.5, 0, 0), (1.2, 0, 0.8), (0.5, 0, 0), (1.2, 0, -0.8),
            (0.5, 0, 0), (1.2, 0, -0.8), (0.5, 0, 0), (1.2, 0, 0.8)]
    dt = 0.005
    t = np.arange(0.0, sum(p[0] for p in plan), dt)
    edges = np.cumsum([0.0] + [p[0] for p in plan])
    k = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, len(plan) - 1)
    v = np.array([plan[i][1] for i in k], dtype=float)
    w = np.array([plan[i][2] for i in k], dtype=float)
    th = np.concatenate([[0.0], np.cumsum(w[:-1] * dt)])
    x = np.concatenate([[0.0], np.cumsum(v[:-1] * np.cos(th[:-1]) * dt)])
    y = np.concatenate([[0.0], np.cumsum(v[:-1] * np.sin(th[:-1]) * dt)])
    return t, x, y, th, w


def test_recovers_roll_pitch_yaw():
    true = FloorGeometry(489.8, 491.6, 310.3, 240.8, math.radians(1.8), 0.12, *CAM, math.radians(0.6), math.radians(0.8))
    base = replace(true, pitch_up=math.radians(3.0), roll=0.0, yaw=0.0)
    t, x, y, th, w = drive()
    frames = []
    for i in range(0, len(t), 13):                       # 約 15 Hz
        c, s = math.cos(th[i]), math.sin(th[i])
        cam = (x[i] + c * CAM[0] - s * CAM[1], y[i] + s * CAM[0] + c * CAM[1])
        frames.append((render(true, cam, th[i]), t[i]))
    tracks = track_pairs(frames, int(base.horizon_v + 60))
    imu = np.c_[t, w * 0.98 - 0.012]                     # 陀螺儀比例少 2%、零點 −0.012
    res = calibrate(base, tracks, imu, gyro_scale=0.98)
    assert "error" not in res, res.get("error")
    assert abs(res["gyro_bias"] + 0.012) < 1e-3
    assert abs(res["roll_deg"] - 0.6) < 0.1
    assert abs(res["pitch_deg"] + 1.8) < 0.15
    assert abs(res["yaw_deg"] - 0.8) < 0.25                 # yaw 對 roll 很敏感（roll 差 0.05° → yaw 約 0.2°）
    assert abs(res["check"]["spurious_slope"]) < abs(res["before"]["spurious_slope"])


def test_write_car_yaml(tmp_path):
    p = tmp_path / "car.yaml"
    p.write_text("camera:\n  width: 640\n  rpy_in_base_deg: [-1.22, -2.99, 0.0]   # 註解\n"
                 "                                         # 第二行註解\n  time_offset_s: -0.03\n\nimu:\n  rate_hz: 200\n")
    write_car_yaml(p, [0.2, -2.1, 0.6], "測試")
    s = p.read_text()
    assert "  floor_rpy_deg: [0.2, -2.1, 0.6]   # 測試\n  time_offset_s" in s
    write_car_yaml(p, [0.3, -2.0, 0.5], "第二次")
    s = p.read_text()
    assert s.count("floor_rpy_deg") == 1 and "[0.3, -2.0, 0.5]" in s
