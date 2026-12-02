"""平面 EKF（tools/planar_ekf.py，076）：合成已知軌跡的地板量測與陀螺儀（含零點），檢查位置 / 航向 / 零點、斷訊、門檻。"""

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from planar_ekf import align_se2, compare_vio, run_offline, rot2  # noqa: E402

BIAS = -0.012


def simulate(segments, rng, gyro_scale=1.0, floor_noise=0.01, still_s=3.0):
    """segments：[(秒, v, ω)]，前面先停 still_s 秒。回傳 floor（CSV 欄位）、imu（t, gz）、真值 (t, x, y, θ)。"""
    dt_i, dt_f = 0.005, 1 / 15
    plan = [(still_s, 0.0, 0.0)] + list(segments) + [(2.0, 0.0, 0.0)]
    t_end = sum(s for s, _, _ in plan)
    t = np.arange(0.0, t_end, dt_i)
    edges = np.cumsum([0.0] + [s for s, _, _ in plan])
    k = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, len(plan) - 1)
    v = np.array([plan[i][1] for i in k])
    w = np.array([plan[i][2] for i in k])
    th = np.concatenate([[0.0], np.cumsum(w[:-1] * dt_i)])
    x = np.concatenate([[0.0], np.cumsum(v[:-1] * np.cos(th[:-1]) * dt_i)])
    y = np.concatenate([[0.0], np.cumsum(v[:-1] * np.sin(th[:-1]) * dt_i)])
    moving = (v != 0) | (w != 0)
    gz = w * gyro_scale + BIAS + rng.normal(0, np.where(moving, 0.06, 0.0007))
    imu = np.c_[t, gz]
    tf = np.arange(dt_f / 2, t_end - dt_f, dt_f)
    vf = np.interp(tf, t, v)
    wf = np.interp(tf, t, w)
    mv = (np.abs(vf) > 0) | (np.abs(wf) > 0)
    noise = np.where(mv, floor_noise, 0.0003)
    floor = np.c_[tf, np.full_like(tf, dt_f), vf + rng.normal(0, noise), rng.normal(0, noise), wf + rng.normal(0, noise),
                  np.full_like(tf, 300.0), np.full_like(tf, 300.0)]
    return floor, imu, np.c_[t, x, y, th]


def test_square_drive_position_heading_bias():
    rng = np.random.default_rng(1)
    segs = []
    for _ in range(4):
        segs += [(5.0, 0.2, 0.0), (1.0, 0.0, 0.0), (math.pi / 2, 0.0, 1.0), (1.0, 0.0, 0.0)]
    floor, imu, gt = simulate(segs, rng)
    res = run_offline(floor, imu)
    tr = res["traj"]
    ex = np.interp(gt[-1, 0], tr[:, 0], tr[:, 1]) - gt[-1, 1]
    ey = np.interp(gt[-1, 0], tr[:, 0], tr[:, 2]) - gt[-1, 2]
    assert math.hypot(ex, ey) < 0.05                                   # 走 4 m 的正方形
    assert abs(math.degrees(tr[-1, 3] - gt[-1, 3])) < 1.0
    assert abs(tr[-1, 7] - BIAS) < 5e-4
    assert res["n_rejected"] == 0


def test_bias_not_dragged_by_gyro_scale_mismatch():
    """陀螺儀比例少 3%：轉彎時和地板的差不能被算進零點（零點只在停車時學）。"""
    rng = np.random.default_rng(2)
    segs = [(6.0, 0.0, 1.0), (1.0, 0.0, 0.0), (6.0, 0.0, 1.0), (1.0, 0.0, 0.0)] * 3
    floor, imu, gt = simulate(segs, rng, gyro_scale=0.97)
    tr = run_offline(floor, imu)["traj"]
    assert abs(tr[-1, 7] - BIAS) < 5e-4
    # 航向在陀螺儀（少 3%）和地板（正確）之間
    turned = gt[-1, 3]
    assert 0.97 * turned - 0.02 < tr[-1, 3] < turned + 0.02


def test_floor_outage_while_stopped_does_not_run_away():
    """前進中地板斷掉、車停了：速度要衰減，不能用最後的 0.2 m/s 一直往前推。"""
    rng = np.random.default_rng(3)
    floor, imu, gt = simulate([(4.0, 0.2, 0.0), (6.0, 0.0, 0.0)], rng, still_s=2.0)
    cut = (floor[:, 0] > 5.9) & (floor[:, 0] < 9.0)                    # 剛停下時開始斷 3 s
    tr = run_offline(floor[~cut], imu)["traj"]
    assert abs(tr[-1, 1] - gt[-1, 1]) < 0.15


def test_gate_rejects_wrong_floor_yaw_rate():
    rng = np.random.default_rng(4)
    floor, imu, gt = simulate([(5.0, 0.2, 0.3)], rng)
    i = np.argmin(np.abs(floor[:, 0] - 5.0))
    floor[i, 4] += 2.0                                                 # 快速原地轉時地板轉角算錯那種
    res = run_offline(floor, imu)
    assert res["n_rejected"] == 1
    assert abs(res["traj"][-1, 3] - gt[-1, 3]) < math.radians(1.0)


def test_align_and_compare_vio():
    ang, tr = align_se2(np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]), np.array([[2.0, 1.0], [2.0, 2.0], [1.0, 2.0]]))
    assert abs(rot2(np.array([2.0, 1.0]), ang)[0] + tr[0]) < 1e-9 and abs(math.degrees(ang) + 90) < 1e-6
    t = np.arange(0.0, 20.0, 0.1)
    traj = np.c_[t, 0.1 * t, np.zeros_like(t), np.zeros((len(t), 6))]
    vio = rot2(np.vstack([0.1 * t, np.zeros_like(t)]), 0.5).T + [3.0, -1.0]
    est = np.c_[t, vio, np.zeros_like(t), np.zeros((len(t), 3)), np.ones_like(t)]
    r = compare_vio(traj, est)
    assert r["aligned_err_rms_m"] < 1e-6 and r["vio_ekf_path_ratio"] == 1.0

