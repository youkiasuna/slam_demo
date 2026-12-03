"""平面 EKF（tools/planar_ekf.py，076）：合成已知軌跡的地板量測與陀螺儀（含零點），檢查位置 / 航向 / 零點、斷訊、門檻。"""

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from planar_ekf import OrderedFusion, align_se2, compare_vio, run_offline, rot2  # noqa: E402

BIAS = -0.012


def simulate(segments, rng, gyro_scale=1.0, floor_noise=0.01, still_s=3.0, gyro_noise=0.06):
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
    gz = w * gyro_scale + BIAS + rng.normal(0, np.where(moving, gyro_noise, 0.0007))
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
    """floor_yaw_moving=True（079 以前的行為）：快速原地轉時地板算錯的轉速被門檻丟掉。"""
    from planar_ekf import EkfParams
    rng = np.random.default_rng(4)
    floor, imu, gt = simulate([(5.0, 0.2, 0.3)], rng)
    i = np.argmin(np.abs(floor[:, 0] - 5.0))
    floor[i, 4] += 2.0                                                 # 快速原地轉時地板轉角算錯那種
    res = run_offline(floor, imu, p=EkfParams(floor_yaw_moving=True))
    assert res["n_rejected"] == 1
    assert abs(res["traj"][-1, 3] - gt[-1, 3]) < math.radians(1.0)


def test_moving_ignores_floor_yaw_rate():
    """預設（080）：動的時候不用地板轉速。地板直走時有假轉動（每公尺 0.03 rad，11-24 A 段量到 0.029）時，
    舊做法被帶偏、新做法航向只剩陀螺儀雜訊；停車時照樣學零點。"""
    from planar_ekf import EkfParams
    rng = np.random.default_rng(6)
    floor, imu, gt = simulate([(60.0, 0.2, 0.0), (1.0, 0.0, 0.0)], rng, gyro_noise=0.01)
    floor[:, 4] += 0.03 * floor[:, 2]
    tr = run_offline(floor, imu)["traj"]
    old = run_offline(floor, imu, p=EkfParams(floor_yaw_moving=True))["traj"]
    err, err_old = abs(tr[-1, 3] - gt[-1, 3]), abs(old[-1, 3] - gt[-1, 3])
    assert err < math.radians(0.6)
    assert err_old > math.radians(1.2) and err_old > 2 * err
    assert abs(tr[-1, 7] - BIAS) < 5e-4


def test_align_and_compare_vio():
    ang, tr = align_se2(np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]), np.array([[2.0, 1.0], [2.0, 2.0], [1.0, 2.0]]))
    assert abs(rot2(np.array([2.0, 1.0]), ang)[0] + tr[0]) < 1e-9 and abs(math.degrees(ang) + 90) < 1e-6
    t = np.arange(0.0, 20.0, 0.1)
    traj = np.c_[t, 0.1 * t, np.zeros_like(t), np.zeros((len(t), 6))]
    vio = rot2(np.vstack([0.1 * t, np.zeros_like(t)]), 0.5).T + [3.0, -1.0]
    est = np.c_[t, vio, np.zeros_like(t), np.zeros((len(t), 3)), np.ones_like(t)]
    r = compare_vio(traj, est)
    assert r["aligned_err_rms_m"] < 1e-6 and r["vio_ekf_path_ratio"] == 1.0


def test_live_reorder_matches_offline():
    """即時：地板量測晚 0.1 s 才到、每筆陀螺儀後處理到「最新 − 0.15 s」→ 和離線一樣；晚超過緩衝的丟掉並計數。"""
    rng = np.random.default_rng(5)
    floor, imu, _ = simulate([(4.0, 0.2, 0.0), (2.0, 0.0, 0.8), (3.0, 0.15, -0.2)], rng)
    ref = run_offline(floor, imu)["traj"]
    t0 = max(floor[0, 0], imu[0, 0])
    fu = OrderedFusion(t0=t0)
    fi = 0
    for t, gz in imu[imu[:, 0] >= t0]:
        while fi < len(floor) and floor[fi, 0] + 0.1 <= t:          # 地板晚 0.1 s 送到
            fu.add_floor(floor[fi, 0], floor[fi, 2], floor[fi, 3], floor[fi, 4], floor[fi, 5])
            fi += 1
        fu.add_gyro(t, gz)
        fu.process_until(t - 0.15)
    fu.process_until(math.inf)
    live = np.array(fu.rows)
    n = min(len(live), len(ref))
    assert fu.n_late == 0 and abs(len(live) - len(ref)) <= 1
    assert np.abs(live[:n, :4] - ref[:n, :4]).max() < 1e-9
    fu.add_floor(fu.ekf.t - 1.0, 0.2, 0.0, 0.0)                     # 比已處理時間舊
    fu.process_until(math.inf)
    assert fu.n_late == 1


def test_predict_ahead_uses_buffer_without_touching_state():
    """發布用的往前推：緩衝區的陀螺儀（轉 0.5 rad/s）與地板速度（0.2 m/s）推到 t_now；正式狀態不變。"""
    fu = OrderedFusion(t0=0.0)
    for k in range(400):                                   # 前 2 s 停著：學零點、正式狀態處理到 2 s
        fu.add_gyro(k * 0.005, BIAS)
    for k in range(30):
        fu.add_floor(k / 15, 0.0, 0.0, 0.0)
    fu.process_until(2.0)
    s0, t0 = fu.ekf.s.copy(), fu.ekf.t
    for k in range(1, 101):                                # 緩衝區：之後 0.5 s 前進 + 左轉
        fu.add_gyro(2.0 + k * 0.005, 0.5 + BIAS)
    for k in range(1, 8):
        fu.add_floor(2.0 + k / 15, 0.2, 0.0, 0.5)
    st = fu.predict_ahead(2.5)
    assert np.array_equal(fu.ekf.s, s0) and fu.ekf.t == t0
    assert abs(st[2] - s0[2] - 0.25) < 0.01                # 航向 +0.5 rad/s × 0.5 s
    assert 0.08 < math.hypot(st[0] - s0[0], st[1] - s0[1]) < 0.11    # 0.2 m/s，第一筆地板在 2.067 s
