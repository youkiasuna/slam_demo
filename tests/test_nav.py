import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import eval_nav  # noqa: E402
from nav.slam_tf_bridge import (map_from_global, matrix_to_quat, planar_odom, quat_to_matrix, rot_z, se3,  # noqa: E402
                                 to_transform, yaw_of)

MANIFEST = {"room_half_m": 4.0, "obstacles": [{"x": 0.0, "y": 0.0, "sx": 1.0, "sy": 1.0}]}


class Q:
    def __init__(self, x, y, z, w):
        self.x, self.y, self.z, self.w = x, y, z, w


def test_quaternion_round_trip():
    r = rot_z(0.7) @ np.array([[1, 0, 0], [0, math.cos(0.2), -math.sin(0.2)], [0, math.sin(0.2), math.cos(0.2)]])
    assert np.allclose(quat_to_matrix(Q(*matrix_to_quat(r))), r)


def test_map_from_global_puts_first_pose_at_start():
    t_global_base = se3(rot_z(1.2), (0.3, -0.2, 0.05))
    start = (-2.8, -2.8, math.pi / 2)
    t_map_base = map_from_global(t_global_base, start) @ t_global_base
    assert t_map_base[0, 3] == pytest.approx(-2.8)
    assert t_map_base[1, 3] == pytest.approx(-2.8)
    assert yaw_of(t_map_base[:3, :3]) == pytest.approx(math.pi / 2)
    assert t_map_base[2, 3] == pytest.approx(0.05)   # 高度不動


def test_clearance_signs():
    far = eval_nav.footprint_points(-2.0, -2.0, 0.0)
    assert eval_nav.clearance(far, MANIFEST) > 0.9
    touching = eval_nav.footprint_points(0.6, 0.0, 0.0)   # 車頭伸進障礙物
    assert eval_nav.clearance(touching, MANIFEST) < 0
    near_wall = eval_nav.footprint_points(3.75, 0.0, 0.0)
    assert eval_nav.clearance(near_wall, MANIFEST) == pytest.approx(3.9 - 3.95, abs=1e-6)


def test_evaluate_goals():
    t = np.linspace(0, 10, 101)
    truth = np.zeros((101, 8))
    truth[:, 0] = t
    truth[:, 1] = -3.0 + 0.1 * t
    truth[:, 2] = -2.0
    truth[:, 7] = 1.0
    goals = [{"goal": [-2.0, -2.0], "status": "succeeded", "start_s": 0.0, "end_s": 10.0}]
    report = eval_nav.evaluate(truth, MANIFEST, goals, stride=1)
    assert report["collision_samples"] == 0
    assert report["goals"][0]["goal_error_m"] == pytest.approx(0.0, abs=1e-6)
    assert report["goals_within_0p2m"] == 1


def test_correction_4dof_moves_vio_pose_onto_reloc():
    from nav.relocalizer import correction_4dof
    t_vio = se3(rot_z(0.3), (1.0, 2.0, 0.16))
    t_reloc = se3(rot_z(0.4), (1.3, 1.8, 0.10))
    corr = correction_4dof(t_reloc, t_vio)
    fixed = corr @ t_vio
    assert fixed[0, 3] == pytest.approx(1.3) and fixed[1, 3] == pytest.approx(1.8)
    assert yaw_of(fixed[:3, :3]) == pytest.approx(0.4)
    assert fixed[2, 3] == pytest.approx(0.16)   # 不改高度


def test_blend_correction_full_and_half():
    from nav.slam_tf_bridge import blend_correction
    t_map_global = se3(rot_z(0.2), (0.5, -0.3, 0.0))
    full = se3(rot_z(0.1), (0.2, 0.1, 0.0))
    assert np.allclose(blend_correction(full, 1.0, t_map_global), full @ t_map_global)
    assert np.allclose(blend_correction(full, 0.0, t_map_global), t_map_global)
    half = blend_correction(full, 0.5, t_map_global)
    assert yaw_of(half[:3, :3]) == pytest.approx(0.25)


def test_needs_keyframe():
    from nav.relocalizer import needs_keyframe
    a = se3(np.eye(3), (0, 0, 0))
    assert needs_keyframe(a, None, 0.3, 15)
    assert not needs_keyframe(se3(np.eye(3), (0.1, 0, 0)), a, 0.3, 15)
    assert needs_keyframe(se3(np.eye(3), (0.4, 0, 0)), a, 0.3, 15)
    assert needs_keyframe(se3(rot_z(math.radians(20)), (0, 0, 0)), a, 0.3, 15)


def test_excitation_keeps_curvature():
    from nav.excitation import excitation_factor
    ks = [excitation_factor(t / 10, 0.5, 3.0) for t in range(60)]
    assert min(ks) == pytest.approx(0.5, abs=0.02) and max(ks) == pytest.approx(1.5, abs=0.02)
    v, w, k = 0.18, 0.3, ks[7]
    assert (w * k) / (v * k) == pytest.approx(w / v)   # 曲率不變


def test_excitation_floor_keeps_curvature():
    from nav.excitation import apply_floor
    v, w = apply_floor(0.04, -0.02, 0.08)
    assert v == pytest.approx(0.08) and w / v == pytest.approx(-0.5)
    v, w = apply_floor(-0.04, 0.02, 0.08)   # 倒退也一樣
    assert v == pytest.approx(-0.08) and w == pytest.approx(0.04)
    assert apply_floor(0.15, 0.1, 0.08) == (0.15, 0.1)
    assert apply_floor(0.0, 0.5, 0.08) == (0.0, 0.5)   # 原地旋轉不動
    v, w = apply_floor(0.03, 0.8, 0.10, max_angular=0.8)   # MPPI 的小線速度 + 大角速度：角速度不再放大
    assert w == pytest.approx(0.8) and v == pytest.approx(0.03)
    v, w = apply_floor(0.04, 0.3, 0.10, max_angular=0.8)   # 放大到 0.10 時角速度 0.75，還在範圍內
    assert v == pytest.approx(0.10) and w == pytest.approx(0.75)
    v, w = apply_floor(0.04, 0.5, 0.10, max_angular=0.8)   # 放大到角速度上限為止，曲率不變
    assert w == pytest.approx(0.8) and w / v == pytest.approx(0.5 / 0.04)


def test_excite_keeps_acceleration_at_low_speed():
    """控制器給很低的速度時，輸出仍隨激勵係數變化（有加減速），且不低於 下限 × 最小係數。"""
    from nav.excitation import excite, excitation_factor
    outs = [excite(0.05, 0.02, excitation_factor(t / 10, 0.5, 3.0), 0.10)[0] for t in range(30)]
    assert max(outs) - min(outs) > 0.09                  # 0.05–0.15：不是固定值
    assert min(outs) >= 0.10 * 0.5 - 1e-6
    v, w = excite(0.05, 0.02, 1.2, 0.10)
    assert w / v == pytest.approx(0.02 / 0.05)            # 曲率不變


def test_consistent_corrections():
    from nav.relocalizer import consistent
    assert consistent((np.array([0.3, 0.1]), 0.02), (np.array([0.35, 0.05]), 0.03), 0.15, 3.0)
    assert not consistent((np.array([0.3, 0.1]), 0.02), (np.array([0.6, 0.1]), 0.02), 0.15, 3.0)
    assert not consistent((np.array([0.0, 0.0]), 0.0), (np.array([0.0, 0.0]), math.radians(10)), 0.15, 3.0)


def test_speed_mismatch_detector():
    from nav.vio_guard import SpeedMismatchDetector
    d = SpeedMismatchDetector(window_s=1.5, margin=0.15)
    # 正常：VIO 與指令相符
    for k in range(40):
        t = k * 0.05
        d.add_vio(t, 0.20)
        d.add_cmd(t, 0.18)
    assert not d.faulty()
    # 車子停了（指令 0），VIO 還以為在動
    d.reset()
    for k in range(40):
        t = 10 + k * 0.05
        d.add_vio(t, 0.36)
        d.add_cmd(t, 0.0)
    assert d.faulty()
    # 資料時間太短不判定
    d.reset()
    for k in range(10):
        d.add_vio(20 + k * 0.02, 0.5)
        d.add_cmd(20 + k * 0.02, 0.0)
    assert not d.faulty()


def test_kill_matching_spares_unrelated_processes():
    """只結束 run_subscribe_msckf 且含設定路徑的程序；同樣含路徑的其他程序（例如 vio_guard 自己）不動。"""
    import subprocess
    import time

    from nav.vio_guard import kill_matching

    cfg = "/tmp/slam_demo_test_kill/estimator_config.yaml"
    sleeper = "import time; time.sleep(30)"
    target = subprocess.Popen(["bash", "-c", f"exec -a run_subscribe_msckf {sys.executable} -c '{sleeper}' config_path:={cfg}"])
    bystander = subprocess.Popen([sys.executable, "-c", sleeper, f"openvins_match:=config_path:={cfg}"])
    try:
        time.sleep(0.2)
        killed = kill_matching(f"config_path:={cfg}")
        assert killed == [target.pid]
        assert target.wait(timeout=5) != 0
        assert bystander.poll() is None
    finally:
        for p in (target, bystander):
            p.kill()
            p.wait()



def test_kill_matching_escalates_for_process_ignoring_sigterm():
    """卡在結束流程（忽略 SIGTERM）的 OpenVINS：still_alive 找得到，SIGKILL 才結束。"""
    import signal
    import subprocess
    import time

    from nav.vio_guard import kill_matching, still_alive

    cfg = "/tmp/slam_demo_test_kill2/estimator_config.yaml"
    stubborn = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)"
    target = subprocess.Popen(["bash", "-c", f"exec -a run_subscribe_msckf {sys.executable} -c '{stubborn}' config_path:={cfg}"])
    try:
        time.sleep(0.3)
        pids = kill_matching(f"config_path:={cfg}")
        assert pids == [target.pid]
        time.sleep(0.3)
        assert still_alive(pids) == [target.pid]
        kill_matching(f"config_path:={cfg}", signal.SIGKILL)
        assert target.wait(timeout=5) == -signal.SIGKILL
    finally:
        target.kill()
        target.wait()


def test_correction_budget_fresh_window():
    from nav.relocalizer import correction_budget

    cfg = {"budget_base_m": 0.3, "budget_per_m": 0.03, "fresh_budget_per_m": 0.08, "fresh_window_m": 20.0}
    assert correction_budget(cfg, 10.0, False) == pytest.approx(0.6)
    assert correction_budget(cfg, 10.0, True) == pytest.approx(1.1)
    # 超過視窗後恢復一般成長率
    assert correction_budget(cfg, 30.0, True) - correction_budget(cfg, 20.0, True) == pytest.approx(0.3)
    # 窄視角錨點之後：起始上限 0.6 m（更新紀錄 029）
    cfg["narrow_budget_base_m"], cfg["narrow_window_m"] = 0.6, 2.0
    assert correction_budget(cfg, 0.0, True, narrow=True) == pytest.approx(0.6)
    assert correction_budget(cfg, 1.0, True, narrow=True) - correction_budget(cfg, 1.0, True) == pytest.approx(0.3)
    assert correction_budget(cfg, 4.5, True, narrow=True) == pytest.approx(correction_budget(cfg, 4.5, True))   # 前 2 m 之後不放寬


def test_weak_large_correction():
    from nav.relocalizer import weak_large_correction

    cfg = {"large_corr_m": 0.5, "large_corr_min_inliers": 100}
    assert weak_large_correction(0.92, 97, cfg)          # b22_s3 那次
    assert not weak_large_correction(0.92, 150, cfg)
    assert not weak_large_correction(0.35, 70, cfg)      # 0.3–0.5 m 內點少的好壞各半，不擋


def test_planar_odom_tf_chain():
    """base_link 高度固定為離地高度；經由 TF 查 vio_global → base_link 要等於 VIO 原始位姿（更新紀錄 014 修正方向錯誤）。"""
    from builtin_interfaces.msg import Time
    from tf2_ros import Buffer

    t_vio_base = se3(rot_z(0.3) @ np.array([[1, 0, 0], [0, math.cos(0.05), -math.sin(0.05)], [0, math.sin(0.05), math.cos(0.05)]]),
                     (1.0, 2.0, -0.21))   # z 已漂移
    t_odom_vio, t_odom_base = planar_odom(t_vio_base, 0.067)
    assert t_odom_base[2, 3] == pytest.approx(0.067)
    np.testing.assert_allclose(t_odom_base[:3, :3], t_vio_base[:3, :3])
    stamp = Time(sec=1)
    buf = Buffer()
    buf.set_transform(to_transform(t_odom_vio, "odom", "vio_global", stamp), "test")
    buf.set_transform(to_transform(t_odom_base, "odom", "base_link", stamp), "test")
    tr = buf.lookup_transform("vio_global", "base_link", stamp).transform.translation
    np.testing.assert_allclose([tr.x, tr.y, tr.z], t_vio_base[:3, 3], atol=1e-9)


def test_partial_loop_correction():
    from nav.slam_tf_bridge import partial_loop_correction

    c, s, yaw = (1.0, -2.0), (0.3, -0.4), math.radians(5.0)
    np.testing.assert_allclose(partial_loop_correction(c, s, yaw, 0.0), np.eye(4), atol=1e-12)
    full = partial_loop_correction(c, s, yaw, 1.0)
    # 迴環位置本身被平移 s，航向轉 yaw
    np.testing.assert_allclose(full @ np.array([1.0, -2.0, 0.5, 1.0]), [1.3, -2.4, 0.5, 1.0], atol=1e-12)
    assert yaw_of(full[:3, :3]) == pytest.approx(yaw)
    half = partial_loop_correction(c, s, yaw, 0.5)
    np.testing.assert_allclose(half @ np.array([1.0, -2.0, 0.0, 1.0]), [1.15, -2.2, 0.0, 1.0], atol=1e-12)


def test_rollback_keyframes_drops_recent_and_rewinds_distance():
    from nav.relocalizer import Keyframe, rollback_keyframes

    kfs = [Keyframe(np.eye(4), np.zeros((0, 2)), np.zeros((0, 32), np.uint8), np.zeros((0, 3)), traveled=0.3 * i, stamp=10.0 + i)
           for i in range(10)]
    kept, traveled = rollback_keyframes(kfs, cutoff=15.0)
    assert [kf.stamp for kf in kept] == [10.0, 11.0, 12.0, 13.0, 14.0]
    assert traveled == pytest.approx(1.2)
    assert rollback_keyframes(kfs, cutoff=5.0) == ([], 0.0)
    kfs[0].origin, kfs[0].stamp = True, 16.0                  # 起點關鍵幀在截止之後存的：仍然保留（更新紀錄 037）
    kept, traveled = rollback_keyframes(kfs, cutoff=5.0)
    assert [kf.origin for kf in kept] == [True] and traveled == 0.0


def test_slow_vio_detector():
    from nav.vio_guard import SlowVioDetector

    def run(cmd_speed, vio_speed):
        d = SlowVioDetector(window_s=4.0, min_cmd=0.06, ratio=0.6)
        for i in range(100):                       # 5 s、20 Hz
            t = i * 0.05
            d.add_cmd(t, cmd_speed)
            d.add_vio(t, vio_speed)
        return d.faulty()

    assert run(0.08, 0.035)          # b6_gt4：真值 0.08、VIO 估 0.01–0.06
    assert not run(0.08, 0.072)      # 正常誤差 10%
    assert not run(0.03, 0.0)        # 指令太小（接近停車）不判斷
    assert not run(0.0, 0.0)

    # 導航剛開始：只有最後 1 s 有指令，前面 4 s 車子靜止、VIO 0（b7_gt1 的誤判）
    d = SlowVioDetector(window_s=4.0, min_cmd=0.06, ratio=0.6)
    for i in range(100):
        t = i * 0.05
        d.add_vio(t, 0.0 if t < 4.0 else 0.1)
        if t >= 4.0:
            d.add_cmd(t, 0.12)
    assert not d.faulty()

    # 到點後 Nav2 不再發指令、車子停了：視窗前段的指令不能拿來和停車後的 VIO 比（stereo057_stereo_s77 的誤判，058）
    # 時間軸照 s77：2.4 s 前在動（0.12），2.4–4.4 s 沒有指令、車子停下，4.4 s 起收到停車的 0 指令
    d = SlowVioDetector(window_s=4.0, min_cmd=0.06, ratio=0.6)
    for i in range(100):
        t = i * 0.05
        d.add_vio(t, 0.12 if t < 2.4 else 0.0)
        if t < 2.4 or t >= 4.4:
            d.add_cmd(t, 0.12 if t < 2.4 else 0.0)
    assert not d.faulty()


def test_stall_check():
    """卡住（另一個速度來源也說沒動）和尺度塌縮（另一個來源說在動）的分辨（123）。"""
    from nav.vio_guard import StallCheck

    def feed(speeds, rate=15.0):
        s = StallCheck(window_s=1.5, still_mps=0.02, stale_s=0.5)
        t = 0.0
        for v in speeds:
            s.add(t, v)
            t += 1.0 / rate
        return s, t - 1.0 / rate

    s, t = feed([0.12] * 30 + [0.001, -0.002, 0.0] * 10)    # nav1214：0.1–0.2 m/s 後停住
    assert s.stalled(t)
    s, t = feed([0.12] * 60)                                 # 還在動：VIO 慢才是尺度塌縮
    assert not s.stalled(t)
    s, t = feed([0.0] * 60)
    assert not s.stalled(t + 1.0)                            # 資料太舊不判斷
    s, t = feed([0.0] * 3)
    assert not s.stalled(t)                                  # 太少不判斷
    s = StallCheck()
    assert not s.stalled(0.0)                                # 沒有資料


def test_still_drift_latch():
    from nav.vio_guard import StillDriftLatch

    d = StillDriftLatch(0.03)
    assert not d.update(True, 0.01)      # 靜止、VIO 沒在漂：不介入
    assert not d.update(False, 0.2)      # 在動：不介入
    assert d.update(True, 0.07)          # 靜止但 VIO 估出速度
    assert d.update(True, 0.0)           # ZUPT 把速度拉回 0 後仍保持
    assert not d.update(False, 0.0)      # 車子再動就解除
    assert not d.update(True, 0.0)


def test_stationary_tracker():
    from nav.vio_guard import StationaryTracker

    st = StationaryTracker(settle_s=0.5)
    assert st.stationary(0.0)                      # 還沒送過指令
    st.on_command(1.0, 0.2, 0.0)
    assert not st.stationary(1.0)
    st.on_command(2.0, 0.0, 0.0)                   # 剛歸零：還在減速
    assert not st.stationary(2.3)
    assert st.stationary(2.6)
    st.on_command(3.0, 0.0, 0.4)                   # 原地轉也是在動
    assert not st.stationary(10.0)
    st.on_command(4.0, 0.0, 0.0)
    assert st.stationary(4.6)


def test_multiview_anchor_recovers_pose_from_rotating_views():
    """原地掃描：VIO 給準確的相對位姿，多個方向的對應點（含 20% 錯誤匹配）一起解出錨點。"""
    sys.path.insert(0, str(ROOT / "tools"))
    import frames
    import cv2
    from nav.relocalizer import multiview_anchor, project

    rng = np.random.default_rng(0)
    intr = np.array([[468.0, 0, 320.0], [0, 468.0, 240.0], [0, 0, 1]])
    ang = rng.uniform(-np.pi, np.pi, 600)                     # 房間四周的牆上的點（距離 2.5–4 m）
    rad = rng.uniform(2.5, 4.0, 600)
    pts_map = np.stack([rad * np.cos(ang), rad * np.sin(ang), rng.uniform(0.05, 1.5, 600)], axis=1)
    # map → odom：重新初始化的 VIO 重力方向和地圖差約 1°（roll、pitch）
    tilt, _ = cv2.Rodrigues(np.radians([0.8, -0.6, 0.0]))
    true = se3(rot_z(0.4) @ tilt, (0.5, -0.3, 0.02))
    views = []
    for heading in np.radians([0, 30, 60, 90]):
        t_odom_base = se3(rot_z(heading), (0.0, 0.0, 0.0))
        t_base_cam = se3(frames.R_BASE_OPTICAL, (0.1, 0.0, 0.16))
        t_odom_cam = t_odom_base @ t_base_cam
        uv, z = project(np.linalg.inv(true @ t_odom_cam), pts_map, intr)
        vis = (z > 0.1) & (uv[:, 0] > 0) & (uv[:, 0] < 640) & (uv[:, 1] > 0) & (uv[:, 1] < 480)
        p, u = pts_map[vis], uv[vis] + rng.normal(0, 0.5, (int(vis.sum()), 2))
        bad = rng.random(len(u)) < 0.2
        u[bad] = rng.uniform([0, 0], [640, 480], (int(bad.sum()), 2))
        views.append((t_odom_cam, p, u))
    est, n_inl, rms, sigma = multiview_anchor(views, intr, [se3(rot_z(0.4 + np.radians(10)), (0.9, -0.1, 0.0))])
    assert np.linalg.norm(est[:2, 3] - true[:2, 3]) < 0.02
    assert abs(yaw_of(est[:3, :3]) - 0.4) < np.radians(0.3)
    assert rms < 1.5 and n_inl > 0.7 * sum(len(u) for _, _, u in views)
    assert max(sigma[:2]) < 0.02                                # 視角涵蓋 90°、地標分散：解很確定

    # 地標全在同一個方向、很遠、視角只差 10°：沿視線方向的位置幾乎不可觀，標準差要反映出來
    far = np.stack([rng.uniform(7.0, 9.0, 300), rng.uniform(-1.0, 1.0, 300), rng.uniform(0.05, 1.5, 300)], axis=1)
    narrow = []
    for heading in np.radians([0, 10]):
        t_odom_cam = se3(rot_z(heading), (0.0, 0.0, 0.0)) @ se3(frames.R_BASE_OPTICAL, (0.1, 0.0, 0.16))
        uv, z = project(np.linalg.inv(true @ t_odom_cam), far, intr)
        vis = (z > 0.1) & (uv[:, 0] > 0) & (uv[:, 0] < 640) & (uv[:, 1] > 0) & (uv[:, 1] < 480)
        narrow.append((t_odom_cam, far[vis], uv[vis] + rng.normal(0, 0.5, (int(vis.sum()), 2))))
    _, _, _, sigma_narrow = multiview_anchor(narrow, intr, [true])
    assert max(sigma_narrow[:2]) > 5 * max(sigma[:2])



def test_multiview_anchor_degenerate_does_not_raise():
    """全是錯誤匹配、初值荒謬（demo_interior11：單張錨點 1e12 m）：不能拋例外，標準差要是無限大或很大。"""
    from nav.relocalizer import multiview_anchor, plausible_anchor

    rng = np.random.default_rng(1)
    intr = np.array([[468.0, 0, 320.0], [0, 468.0, 240.0], [0, 0, 1]])
    views = [(se3(rot_z(h), (0.0, 0.0, 0.0)), rng.uniform(-3, 3, (8, 3)), rng.uniform(0, 640, (8, 2))) for h in (0.0, 0.8)]
    crazy = se3(rot_z(0.6), (-1.6e12, 6e11, 0.0))
    _, n_inl, _, sigma = multiview_anchor(views, intr, [crazy])
    assert n_inl < 8 or max(sigma) > 1.0
    assert not plausible_anchor(crazy)

    import cv2
    tilt, _ = cv2.Rodrigues(np.radians([1.5, -1.0, 0.0]))
    assert plausible_anchor(se3(rot_z(2.0) @ tilt, (0.5, -2.0, 0.1)))           # 重新初始化的正常傾角差
    tilt, _ = cv2.Rodrigues(np.radians([25.0, 0.0, 0.0]))
    assert not plausible_anchor(se3(tilt, (0.5, -2.0, 0.0)))                    # 傾 25°：退化的 PnP
    assert not plausible_anchor(se3(rot_z(0.3), (0.5, -2.0, 3.0)))               # 高度差 3 m
    bad = np.eye(4); bad[0, 3] = np.nan
    assert not plausible_anchor(bad)


def test_visible_keyframes_prefers_overlap_over_distance():
    """車子在房間內部看向外牆：遠處（3 m）看同一面牆的關鍵幀要選中，旁邊（0.5 m）但看別處的不要。"""
    sys.path.insert(0, str(ROOT / "tools"))
    import frames
    from nav.relocalizer import Keyframe, visible_keyframes

    rng = np.random.default_rng(2)
    intr = np.array([[468.0, 0, 320.0], [0, 468.0, 240.0], [0, 0, 1]])
    wall = np.stack([np.full(400, 3.0), rng.uniform(-2, 2, 400), rng.uniform(0.05, 1.5, 400)], axis=1)   # x = 3 的牆
    side = np.stack([rng.uniform(-2, 2, 400), np.full(400, 3.0), rng.uniform(0.05, 1.5, 400)], axis=1)   # y = 3 的牆

    def cam(x, y, yaw):
        return se3(rot_z(yaw), (x, y, 0.0)) @ se3(frames.R_BASE_OPTICAL, (0.1, 0.0, 0.16))

    def kf(t, pts):
        return Keyframe(t_map_cam=t, keypoints=np.zeros((len(pts), 2)), descriptors=np.zeros((len(pts), 32), np.uint8),
                        points_map=pts)

    far_same = kf(cam(-1.5, 0.3, 0.2), wall)          # 外圈、離車子 1.5 m 以上，看同一面牆
    near_other = kf(cam(0.3, 0.2, np.pi / 2), side)   # 就在旁邊，但朝向差 90°
    behind = kf(cam(0.0, 0.0, np.pi), wall)           # 朝反方向
    now = cam(0.0, 0.0, 0.0)
    got = visible_keyframes([near_other, behind, far_same], now, intr)
    assert got == [far_same]
    # 尺度差太多（牆在 0.6 m 外建立、現在 3 m 外）不選
    close = kf(cam(2.4, 0.0, 0.0), wall[np.abs(wall[:, 1]) < 0.4])   # 0.6 m 外只看得到這一小塊
    assert visible_keyframes([close], now, intr) == []


def test_guided_matches_finds_offset_view():
    """關鍵幀與目前畫面視角不同、預測位姿偏了 0.2 m：投影引導匹配要找回正確的對應（描述子帶雜訊、有重複紋理）。"""
    sys.path.insert(0, str(ROOT / "tools"))
    import frames
    from nav.relocalizer import Keyframe, guided_matches, project

    rng = np.random.default_rng(3)
    intr = np.array([[468.0, 0, 320.0], [0, 468.0, 240.0], [0, 0, 1]])
    pts = np.stack([np.full(300, 3.0), rng.uniform(-2, 2, 300), rng.uniform(0.05, 1.5, 300)], axis=1)
    base_desc = rng.integers(0, 256, (20, 32), dtype=np.uint8)          # 只有 20 種描述子：重複紋理
    kf_desc = base_desc[rng.integers(0, 20, 300)].copy()
    kf = Keyframe(t_map_cam=np.eye(4), keypoints=np.zeros((300, 2)), descriptors=kf_desc, points_map=pts)
    cam_true = se3(rot_z(0.15), (0.3, 0.2, 0.0)) @ se3(frames.R_BASE_OPTICAL, (0.1, 0.0, 0.16))
    uv, z = project(np.linalg.inv(cam_true), pts, intr)
    vis = (z > 0.1) & (uv[:, 0] > 0) & (uv[:, 0] < 640) & (uv[:, 1] > 0) & (uv[:, 1] < 480)
    kp_xy = uv[vis] + rng.normal(0, 0.5, (int(vis.sum()), 2))
    desc = kf_desc[vis].copy()
    flip = rng.random(desc.shape) < 0.05                               # 描述子少量位元不同
    desc[flip] ^= rng.integers(1, 256, int(flip.sum()), dtype=np.uint8)
    cam_pred = se3(rot_z(0.15 + np.radians(2)), (0.5, 0.2, 0.0)) @ se3(frames.R_BASE_OPTICAL, (0.1, 0.0, 0.16))
    obj, img = guided_matches(kp_xy, desc, kf, np.linalg.inv(cam_pred), intr)
    truth = {tuple(np.round(p, 6)): tuple(np.round(u, 3)) for p, u in zip(pts[vis], kp_xy)}
    correct = sum(truth.get(tuple(np.round(o, 6))) == tuple(np.round(i, 3)) for o, i in zip(obj, img))
    assert correct >= 0.4 * vis.sum() and correct >= 0.75 * len(obj)    # RANSAC 能處理的外點比例
    import cv2                                                          # 對照：全域暴力匹配 + 比例測試幾乎全被擋掉
    bf = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(desc, kf_desc, k=2)
    good = [p[0] for p in bf if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    assert len(good) < 0.2 * correct


def test_trusted_pose():
    from nav.relocalizer import trusted_pose

    hist = [(t, se3(rot_z(0.0), (t, 0.0, 0.0))) for t in (1.0, 2.0, 3.0, 4.0)]
    assert trusted_pose(hist, 3.5)[0, 3] == 3.0       # 最後一個不晚於 cutoff 的
    assert trusted_pose(hist, 4.0)[0, 3] == 4.0
    assert trusted_pose(hist, 0.5) is None
    assert trusted_pose([], 10.0) is None


def test_scan_command_timeline():
    from nav.vio_guard import scan_command

    args = (8.0, 1.3, 4.0, 12, 0.4)
    assert scan_command(0.0, *args) == 0.0 and scan_command(7.9, *args) == 0.0     # 先停著讓 VIO、重新定位試試看
    assert scan_command(8.5, *args) == 0.4                                         # 第 1 次轉
    assert scan_command(10.0, *args) == 0.0                                        # 停下來比對
    assert scan_command(8.0 + 5.3 + 0.5, *args) == 0.4                             # 第 2 次轉
    assert scan_command(8.0 + 12 * 5.3 + 0.5, *args) == 0.0                        # 轉滿一圈後停住


def test_recovery_turn_scans_blind_when_vio_never_returns():
    from nav.vio_guard import recovery_turn

    scan = (8.0, 1.3, 4.0, 12, 0.4)
    assert recovery_turn(105.0, 100.0, None, 15.0, scan) == 0.0          # 剛重啟：先等 VIO
    assert recovery_turn(115.5, 100.0, None, 15.0, scan) == 0.4          # 15 s 還沒有 VIO：直接轉
    assert recovery_turn(118.0, 100.0, None, 15.0, scan) == 0.0          # 停下來讓 OpenVINS 靜止初始化
    assert recovery_turn(120.0, 100.0, 118.5, 15.0, scan) == 0.0         # VIO 回來：照一般流程先停 8 s
    assert recovery_turn(127.0, 100.0, 118.5, 15.0, scan) == 0.4


def test_warmup_route_stays_near_start_corner():
    sys.path.insert(0, str(ROOT / "sim"))
    from collect_driver import build_smooth_path, warmup_route

    r = 2.8
    route = warmup_route([[-r, -r], [-r, r], [r, r], [r, -r], [-r, -r]])
    assert route[0] == route[-1] == [-r, -r]                       # 回到出發點
    assert np.allclose(route[1], [-r, -r + 1.5]) and np.allclose(route[2], [-r + 1.2, -r])
    path = np.array(build_smooth_path(route))
    assert np.all(np.abs(path - [-r, -r]).max(axis=1) <= 1.55)     # 不離開出發角 1.5 m 外


def test_nearest_lethal_m():
    from nav.vio_guard import nearest_lethal_m

    w = h = 61
    grid = np.zeros((h, w), np.int16)
    assert nearest_lethal_m(grid.ravel(), w, h, 0.05) == float("inf")
    grid[30, 36] = 100                                   # 中心右邊 6 格
    grid[30, 20] = 99                                    # 內切（99）不算
    assert nearest_lethal_m(grid.ravel(), w, h, 0.05) == pytest.approx(0.30)


def test_rear_clear_and_clearance():
    from nav.vio_guard import clearance_from, lethal_points, rear_clear

    w = h = 60
    grid = np.zeros((h, w), np.int16)
    grid[30, 36] = 100                                   # 車子 (0, 0) 前方 0.325 m（格心）
    pts = lethal_points(grid.ravel(), w, h, 0.05, (-1.5, -1.5))
    assert clearance_from(pts, (0.0, 0.0)) == pytest.approx(0.3354, abs=0.01)
    assert rear_clear(pts, (0.0, 0.0), 0.0, 0.2)        # 朝 +x：障礙物在前方，後面空
    assert not rear_clear(pts, (0.0, 0.0), np.pi, 0.2)  # 朝 −x：障礙物在車尾後方
    assert clearance_from(pts, (-0.2, 0.0)) > clearance_from(pts, (0.0, 0.0))
    assert clearance_from(lethal_points(np.zeros(w * h), w, h, 0.05, (0, 0)), (0, 0)) == float("inf")


def test_cam_heading_and_angle_diff():
    sys.path.insert(0, str(ROOT / "tools"))
    import frames
    from nav.relocalizer import angle_diff_deg, cam_heading

    for yaw in (0.0, 1.0, -2.5):
        t = se3(rot_z(yaw), (0.0, 0.0, 0.0)) @ se3(frames.R_BASE_OPTICAL, (0.1, 0.0, 0.16))
        assert cam_heading(t) == pytest.approx(yaw)        # 光學座標 z 朝車頭方向
    assert angle_diff_deg(np.radians(179), np.radians(-179)) == pytest.approx(2.0)
    assert angle_diff_deg(0.0, np.radians(94)) == pytest.approx(94.0)


def test_starts_new_vio():
    from nav.relocalizer import starts_new_vio

    # b21_s3：310.2 判定失效，舊的 OpenVINS 又發到 310.40；新的 316.01 才有第一筆
    assert not starts_new_vio(310.35, 310.40, 310.2)      # 舊 VIO 收到結束訊號後的連續位姿
    assert starts_new_vio(310.40, 316.01, 310.2)          # 新 VIO 初始化後的第一筆
    assert starts_new_vio(300.0, 305.0, 304.0)            # 舊 VIO 失效前就停了
    assert not starts_new_vio(290.0, 300.0, 304.0)        # 失效前的舊位姿
    assert starts_new_vio(None, 5.0, 4.0)


def test_ratio_matcher_matches_exact_hamming():
    from nav.hamming import RatioMatcher, gpu_available

    rng = np.random.default_rng(0)
    dbs = [rng.integers(0, 256, (n, 32), dtype=np.uint8) for n in (500, 1000, 1, 300)]
    q = rng.integers(0, 256, (400, 32), dtype=np.uint8)
    flips = np.packbits(rng.random((200, 256)) < 0.03, axis=1)
    q[:200] = dbs[1][:200] ^ flips                         # 前 200 個是第 2 張關鍵幀的描述子翻掉約 8 個位元
    q[200:260] = dbs[3][:60] ^ flips[:60]

    def exact(db):                                          # 逐位元算 Hamming 距離的參考答案
        if len(db) < 2:
            return set()
        d = np.unpackbits(q[:, None, :] ^ db[None, :, :], axis=2).sum(axis=2)
        two = np.sort(d, axis=1)[:, :2]
        ok = two[:, 0] < 0.75 * two[:, 1]
        return {(int(i), int(np.argmin(d[i]))) for i in np.flatnonzero(ok)}

    want = [exact(db) for db in dbs]
    assert len(want[1]) >= 190 and len(want[3]) >= 55 and want[2] == set()
    for gpu in ([False, True] if gpu_available() else [False]):   # GPU 版在 pixi 的 depth 環境才測得到
        got = RatioMatcher(use_gpu=gpu, chunk=3).match(q, dbs)
        assert [set(map(tuple, g.tolist())) for g in got] == want


def test_keyframe_matches_same_as_knnmatch():
    """relocalizer 改用 RatioMatcher 後，每張關鍵幀的匹配與原本逐張 knnMatch + 比例測試相同（沒有深度的點不用）。"""
    from types import SimpleNamespace

    import cv2
    from nav.hamming import RatioMatcher
    from nav.relocalizer import Keyframe, Relocalizer

    rng = np.random.default_rng(3)
    kfs = []
    for n in (300, 600, 1):
        pts = rng.uniform(-2, 2, (n, 3))
        pts[rng.random(n) < 0.2] = np.nan                  # 深度無效
        kfs.append(Keyframe(np.eye(4), rng.uniform(0, 640, (n, 2)), rng.integers(0, 256, (n, 32), dtype=np.uint8), pts))
    desc = rng.integers(0, 256, (500, 32), dtype=np.uint8)
    desc[:250] = kfs[1].descriptors[:250] ^ np.packbits(rng.random((250, 256)) < 0.03, axis=1)
    desc[250:330] = kfs[0].descriptors[:80]
    kps = [cv2.KeyPoint(float(x), float(y), 31) for x, y in rng.uniform(0, 640, (500, 2))]

    got = Relocalizer.keyframe_matches(SimpleNamespace(ratio_matcher=RatioMatcher(use_gpu=False)), kps, desc, kfs)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    for kf, (obj, img, n) in zip(kfs, got):
        good = [p[0] for p in bf.knnMatch(desc, kf.descriptors, k=2) if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
        keep = [m for m in good if np.all(np.isfinite(kf.points_map[m.trainIdx]))]
        assert n == len(good)
        np.testing.assert_array_equal(obj, np.array([kf.points_map[m.trainIdx] for m in keep]).reshape(-1, 3))
        np.testing.assert_array_equal(img, np.array([kps[m.queryIdx].pt for m in keep]).reshape(-1, 2))
    assert got[1][2] >= 240 and got[2][2] == 0


def test_correction_into_obstacle():
    """b22_s3：obstacle_03（x −0.85…−0.16、y −0.33…−0.03）。修正把相機從 0.46 m 外推到 0.07 m 要擋；往外推、空地裡的修正不擋。"""
    from nav.relocalizer import correction_into_obstacle, occupied_dist

    grid = np.zeros((200, 200), np.int8)
    origin, res = (-5.0, -5.0), 0.05
    i0, i1 = int((-0.85 + 5) / res), int((-0.16 + 5) / res)
    j0, j1 = int((-0.33 + 5) / res), int((-0.03 + 5) / res)
    grid[j0:j1 + 1, i0:i1 + 1] = 100
    assert occupied_dist(grid, origin, res, (-0.21, -0.79), 1.0) == pytest.approx(0.46, abs=0.04)
    assert occupied_dist(grid, origin, res, (3.0, 3.0), 1.0) == 1.0
    assert correction_into_obstacle(grid, origin, res, (-0.21, -0.79), (-0.25, -0.40), 0.15)
    assert not correction_into_obstacle(grid, origin, res, (-0.16, -0.26), (-0.34, -0.95), 0.15)   # 往外推
    assert not correction_into_obstacle(grid, origin, res, (-0.30, -1.50), (-0.30, -1.20), 0.15)   # 都在空地


def test_mv_uncertain():
    from nav.relocalizer import mv_uncertain

    cfg = {"mv_max_sigma_m": 0.10, "mv_max_sigma_deg": 2.0, "mv_narrow_max_sigma_m": 0.02}
    assert mv_uncertain(0.054, 0.97, True, cfg)            # b22_s57：方向差 0°，錯 0.83 m
    assert not mv_uncertain(0.008, 0.05, True, cfg)        # b22_s21：方向差 0°，誤差 0.16 m
    assert not mv_uncertain(0.054, 0.97, False, cfg)       # 方向差夠時照舊
    assert mv_uncertain(0.03, 2.5, False, cfg)


def test_scan_doubtful_defers_large_unconfirmed_depth_shift():
    """086 稽核：誤差 > 0.4 m 的多視角錨點都是深度「無法判斷」且建議修正 ≥ 0.36 m。"""
    from mapping.scan_match import MatchResult
    from nav.relocalizer import scan_doubtful

    def r(dx, dy):
        return MatchResult(dx=dx, dy=dy, dyaw=0.0, score=0.5, score_zero=0.4, inliers=6, points=30, min_drop=0.0)

    cfg = {"scan_doubt_m": 0.35}
    assert scan_doubtful(r(-0.45, -0.27), "無法判斷", cfg)       # corr_phone_a2 s57：建議修 0.52 m，錨點錯 2.48 m
    assert not scan_doubtful(r(-0.24, -0.07), "無法判斷", cfg)   # corr_clean s57：0.25 m（錯 0.28 m，這條擋不到）
    assert not scan_doubtful(r(-0.45, -0.27), "符合", cfg)
    assert not scan_doubtful(None, "無法判斷", cfg)               # 深度點不夠、沒有比對結果
    assert not scan_doubtful(r(-0.45, -0.27), "無法判斷", {"scan_doubt_m": 0.0})   # 關閉


def test_heading_prior_tracks_rotation_until_old_vio_ends():
    """b22_s33：判定失效前 1 s 地圖朝向 30°，之後舊 VIO 又轉了 −12.6° 才停（真實停在 17.4°）。"""
    from nav.relocalizer import HeadingPrior, wrap

    d = np.radians
    h = HeadingPrior()
    h.update(d(100.0))
    h.reset((d(30.0), d(100.0)), chained=False, waiting=False)
    h.update(d(87.4))                                       # 舊 VIO 收到結束訊號前後的最後幾筆
    h.new_session(d(-90.0), gap_s=3.7)
    h.update(d(-90.0))
    assert np.degrees(h.predict(d(-90.0))) == pytest.approx(17.4)
    assert np.degrees(wrap(h.predict(d(85.0)))) == pytest.approx(-167.6)   # 新 VIO 轉了 175°
    h.update(d(-100.2))                                     # 連續重啟：這段 VIO 共轉了 −10.2°
    h.reset(None, chained=True, waiting=False)
    h.new_session(d(180.0), gap_s=6.4)
    assert np.degrees(h.predict(d(180.0))) == pytest.approx(7.2)
    h.reset(None, chained=True, waiting=True)               # 上次重啟後新的 VIO 一直沒出來（可能盲掃過）
    h.new_session(d(0.0), gap_s=5.0)
    assert h.predict(d(0.0)) is None
    h2 = HeadingPrior()
    h2.update(0.0)
    h2.reset((0.0, 0.0), chained=False, waiting=False)
    h2.new_session(0.0, gap_s=20.0)                         # 空檔太久（vio_guard 15 s 後會盲掃）
    assert h2.predict(0.0) is None


def test_recovery_drift():
    from nav.vio_guard import RecoveryDrift

    r = RecoveryDrift()
    assert r.update(10.0, (5.0, 5.0), False) == 0.0          # 正常導航中不算
    r.reset()                                                 # 判定失效
    assert r.update(10.5, (5.2, 5.0), True) == 0.0           # 舊的 OpenVINS 結束前還在送：不能當起點
    assert r.update(14.0, (0.0, 0.0), True) == 0.0           # 中斷 3.5 s 後新的 VIO 第一筆
    assert abs(r.update(14.1, (0.3, 0.4), True) - 0.5) < 1e-9
    r.reset()                                                 # 連續重啟
    assert r.update(14.2, (0.3, 0.4), True) == 0.0
    assert r.update(18.0, (0.0, 0.0), True) == 0.0
    assert abs(r.update(18.1, (0.0, 0.1), True) - 0.1) < 1e-9
    assert r.update(18.2, (0.0, 0.2), False) == 0.0          # 錨定，回到正常導航


def test_drifted_views():
    from nav.relocalizer import drifted_views

    assert drifted_views([], (0.0, 0.0), 0.15) == []
    assert drifted_views([(0.0, 0.0), (0.1, 0.05), (0.3, 0.2)], (0.02, 0.0), 0.15) == [2]
    assert drifted_views([(0.0, 0.0), (0.05, 0.0)], (0.5, 0.25), 0.15) == [0, 1]


def test_detection_active():
    from nav.vio_guard import detection_active

    assert detection_active(5.0, 0.0, None, 20.0, 3.0) == (False, False)      # VIO 還沒輸出
    assert detection_active(5.0, 0.0, 3.0, 20.0, 3.0) == (False, False)       # VIO 第一筆後 2 s
    assert detection_active(7.0, 0.0, 3.0, 20.0, 3.0) == (True, False)        # 速度不符先開
    assert detection_active(21.0, 0.0, None, 20.0, 3.0) == (True, True)       # 寬限期過後全開


def test_fallback_anchor_follows_rotation_during_scan():
    from nav.relocalizer import cam_heading, fallback_anchor
    from nav.slam_tf_bridge import rot_z, se3

    r_bc = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])   # 光學座標：z 朝 base 前方
    t_base_cam = se3(r_bc, (0.18, 0.0, 0.16))
    base = lambda x, y, yaw: se3(rot_z(yaw), (x, y, 0.065))
    fallback = base(1.0, 2.0, math.radians(90)) @ t_base_cam          # 截止時：map (1, 2)、朝北
    now_odom = base(0.3, -0.2, math.radians(30)) @ t_base_cam         # 新 odom 裡現在的位姿：原地掃描轉了 120°
    predicted = math.radians(90 + 120)                                # 朝向先驗：截止時的朝向 + 轉過的角度
    xy, yaw = fallback_anchor(fallback, now_odom, t_base_cam, predicted)
    anchor = se3(rot_z(yaw), (xy[0], xy[1], 0.0))
    base_now = anchor @ now_odom @ np.linalg.inv(t_base_cam)
    assert np.allclose(base_now[:2, 3], (1.0, 2.0), atol=1e-9)        # base 還在截止時的位置
    assert abs(math.remainder(cam_heading(anchor @ now_odom) - predicted, 2 * math.pi)) < 1e-9
    # 沒有朝向先驗：照舊假設相機沒動
    xy0, yaw0 = fallback_anchor(fallback, now_odom, t_base_cam, None)
    assert abs(math.degrees(math.remainder(yaw0 - yaw, 2 * math.pi))) > 100   # 差掉掃描轉的 120°


def test_view_fallback_uses_consistent_single_view_anchors():
    from nav.relocalizer import view_fallback
    from nav.slam_tf_bridge import rot_z, se3

    def view(x, y, yaw_deg, n, base=(0.0, 0.0)):
        return (0.0, np.eye(4), None, None, se3(rot_z(math.radians(yaw_deg)), (x, y, 0.0)), n, np.array(base))

    # 12-04 doubt_a s11：兩個單張錨點 (-2.82, -1.10)、(-2.82, -1.09)，各 21 點，湊不到多視角解的 150 點
    xy, yaw, k, n = view_fallback([view(-2.82, -1.10, 179.9, 21), view(-2.82, -1.09, 180.0, 21)], (0.0, 0.0), 0.15, 0.15, 3.0)
    assert np.allclose(xy, (-2.82, -1.095)) and k == 2 and n == 42
    assert abs(math.degrees(math.remainder(yaw - math.pi, 2 * math.pi))) < 0.1   # 179.9° 與 180.0°（-180°）的平均不是 0°
    # 一個離群的視角：取內點多的一群（b13warm_gt1：22 點的 (-1.43, 0.33) 對上 3 個 (-1.97, -2.55)）
    views = [view(-1.43, 0.33, 73.9, 22), view(-1.97, -2.54, 101.6, 32), view(-1.97, -2.55, 101.6, 32), view(-1.96, -2.55, 101.7, 36)]
    xy, _, k, n = view_fallback(views, (0.0, 0.0), 0.15, 0.15, 3.0)
    assert np.allclose(xy, (-1.97, -2.55)) and k == 3 and n == 100
    # 兩群差不多：不用
    assert view_fallback([view(0.0, 0.0, 0.0, 30), view(1.0, 0.0, 0.0, 31)], (0.0, 0.0), 0.15, 0.15, 3.0) is None
    # 位置一致但航向差太多、又沒有朝向先驗：不用
    assert view_fallback([view(0.0, 0.0, 0.0, 30), view(0.0, 0.0, 10.0, 31)], (0.0, 0.0), 0.15, 0.15, 3.0) is None
    # VIO 的 base 位置和現在差太多（VIO 在漂）的視角不用；沒有視角時 None
    assert view_fallback([view(0.0, 0.0, 0.0, 30, base=(0.5, 0.0))], (0.0, 0.0), 0.15, 0.15, 3.0) is None
    assert view_fallback([], (0.0, 0.0), 0.15, 0.15, 3.0) is None


def test_view_fallback_manual_recovery_keeps_views_after_driving_and_uses_prior_yaw():
    """093：12-08 實車 manual 恢復，三個單張錨點收集後車子被開走約 1 m，航向 106.6–113.7° 分成兩群，結果都沒用上。"""
    from nav.relocalizer import view_fallback
    from nav.slam_tf_bridge import rot_z, se3

    cam = se3(rot_z(math.radians(-90.0)), (0.1, -0.1, 0.0))   # 相機在 odom 的位姿（視角收集時）

    def view(x, y, yaw_deg, n):
        return (0.0, cam, None, None, se3(rot_z(math.radians(yaw_deg)), (x, y, 0.0)), n, np.array([0.0, 0.05]))

    views = [view(2.22, 0.31, 113.7, 20), view(2.10, 0.28, 113.3, 23), view(2.07, 0.44, 106.6, 22)]
    now = (-0.6, -0.85)
    # 照舊（scan）：車子離視角 > 0.15 m 就全部不用
    assert view_fallback(views, now, 0.15, 0.15, 3.0, math.radians(105.0)) is None
    # manual 不篩位置；同一群航向不一致、又沒有先驗：不用
    assert view_fallback([views[1], view(2.12, 0.30, 106.6, 22)], now, None, 0.15, 3.0) is None
    # 有先驗：用最大的一群（前兩個，第三個離 0.16–0.20 m、不算矛盾），航向取先驗，相機在 map 的位置保持各視角 PnP 的結果
    xy, yaw, k, n = view_fallback(views, now, None, 0.15, 3.0, math.radians(105.0))
    assert k == 2 and n == 43 and abs(math.degrees(yaw) - 105.0) < 1e-9
    pm = np.median([(v[4] @ cam)[:2, 3] for v in views[:2]], axis=0)
    assert np.allclose((se3(rot_z(yaw), (xy[0], xy[1], 0.0)) @ cam)[:2, 3], pm, atol=1e-9)
    # 沒有先驗、航向一致時照舊取平均
    _, yaw2, _, _ = view_fallback(views[:2], now, None, 0.15, 3.0)
    assert abs(math.degrees(yaw2) - 113.5) < 0.01
    # 真的矛盾（離 > 0.3 m）的視角內點多：不用
    assert view_fallback(views[:2] + [view(3.0, 0.3, 110.0, 30)], now, None, 0.15, 3.0, math.radians(105.0)) is None


def test_command_dead_reckoning():
    from nav.vio_guard import CommandDeadReckoning

    d = CommandDeadReckoning()
    d.on_command(0.2)
    assert d.on_pose(0.0, (1.0, 1.0), math.pi / 2) == 0.0          # 第一筆當起點
    gap = 0.0
    for k in range(1, 51):                                          # 朝北 0.2 m/s 走 5 s，VIO 也一樣
        gap = d.on_pose(0.1 * k, (1.0, 1.0 + 0.02 * k), math.pi / 2)
    assert gap < 1e-9
    d.reset(); d.on_command(0.2)
    d.on_pose(0.0, (0.0, 0.0), 0.0)
    for k in range(1, 51):                                          # VIO 只估出一半的速度：5 s 後差 0.5 m
        gap = d.on_pose(0.1 * k, (0.01 * k, 0.0), 0.0)
    assert abs(gap - 0.5) < 1e-9


def test_rotating_tracker():
    from nav.vio_guard import RotatingTracker

    r = RotatingTracker(settle_s=0.5)
    r.on_command(0.0, 0.2, 0.3)
    assert not r.rotating(0.1)                 # 還在前進
    r.on_command(1.0, 0.0, 0.4)
    assert not r.rotating(1.2)                 # 線速度剛歸零，車子還在減速
    assert r.rotating(1.6)
    r.on_command(2.0, 0.0, 0.0)
    assert not r.rotating(2.1)                 # 停止轉動
    r.on_command(3.0, 0.0, -0.4)
    assert r.rotating(3.0)                     # 線速度一直是 0：不用再等


def test_sessions_agree():
    from nav.relocalizer import sessions_agree

    e = [(1.0, (2.37, 2.31)), (2.0, (2.41, 2.36))]
    assert not sessions_agree(e, 3, 0.15)                      # 只有兩段
    e.append((3.0, (2.44, 2.36)))
    assert sessions_agree(e, 3, 0.15)                          # b32_s3 那三段
    assert not sessions_agree(e + [(4.0, (2.80, 2.36))], 3, 0.15)
    assert sessions_agree(e + [(3.0, (2.43, 2.35))], 3, 0.15)  # 同一段取最後一筆


def test_chained_scan_decision():
    from nav.vio_guard import chained_scan_decision

    assert chained_scan_decision(True, 0, 1) == (True, False, 0)       # 第一次就能掃描：照常
    assert chained_scan_decision(False, 0, 1) == (True, True, 1)       # 不能掃描的恢復沒錨定：改慢速掃描
    assert chained_scan_decision(False, 0, 2) == (False, False, 1)     # 門檻 2：再等一次
    assert chained_scan_decision(False, 1, 2) == (True, True, 2)


def test_occupied_near():
    from nav.relocalizer import occupied_near

    grid = np.zeros((40, 40), np.int8)
    grid[20, 25] = 100                                   # 格子 (i=25, j=20) → 世界 (1.25, 1.0)，解析度 0.05、原點 (0, 0)
    assert occupied_near(grid, (0.0, 0.0), 0.05, (1.25, 1.0), 0.12)
    assert occupied_near(grid, (0.0, 0.0), 0.05, (1.15, 1.0), 0.12)   # 2 格外，在半徑內
    assert not occupied_near(grid, (0.0, 0.0), 0.05, (0.9, 1.0), 0.12)
    grid[5, 5] = -1                                      # unknown 不算
    assert not occupied_near(grid, (0.0, 0.0), 0.05, (0.25, 0.25), 0.12)
    assert not occupied_near(grid, (0.0, 0.0), 0.05, (-5.0, -5.0), 0.12)  # 地圖外
    assert not occupied_near(grid, (0.0, 0.0), 0.05, (-0.3, 1.0), 0.12)   # 略出地圖（b26_s3 曾丟出 ValueError）
    grid[20, 0] = 100
    assert occupied_near(grid, (0.0, 0.0), 0.05, (-0.1, 1.0), 0.12)       # 地圖外 2 格，半徑內有 occupied
    assert not occupied_near(grid, (0.0, 0.0), 0.05, (2.3, 1.0), 0.12)    # 右側略出地圖


def test_nav_nodes_have_no_undefined_names():
    """ROS 節點的回呼大多沒有單元測試，打錯變數名要到模擬中才會讓節點結束（demo_interior13：localize 用了已刪掉的 here）。"""
    from pyflakes.api import check
    from pyflakes.messages import UndefinedLocal, UndefinedName
    from pyflakes.reporter import Reporter
    import io

    class Collect(Reporter):
        def __init__(self):
            super().__init__(io.StringIO(), io.StringIO())
            self.bad = []

        def flake(self, message):
            if isinstance(message, (UndefinedName, UndefinedLocal)):
                self.bad.append(str(message))

    rep = Collect()
    for f in sorted((ROOT / "nav").glob("*.py")):
        check(f.read_text(encoding="utf-8"), str(f), rep)
    assert rep.bad == []


def test_wedge_escape_triggers_after_stuck_and_tracks_own_path():
    from nav.vio_guard import WedgeEscape
    w = WedgeEscape(stuck_s=10.0, dist=0.15)
    # 朝 +y 開了 0.3 m 後停住（b35_s57：車角卡在障礙物角旁）
    for k in range(31):
        w.on_pose(k * 0.1, 0.0, -0.3 + 0.01 * k, math.pi / 2)
    t = 3.0
    for k in range(1, 120):
        w.on_pose(t + k * 0.1, 0.0, 0.0, math.pi / 2)
    assert not w.should_escape(t + 5.0, True)        # 還沒滿 10 s
    assert w.should_escape(t + 11.0, True) and w.came_from_behind()
    assert not w.should_escape(t + 11.0, False)      # 沒有執行中的目標
    w.escaped(t + 11.0)
    assert not w.should_escape(t + 12.0, True)       # 剛退過
    # 原地轉到朝 +x 後卡住：剛走過的路在車子左側，不是正後方（方向改由 escape_direction 依 costmap 決定）
    w2 = WedgeEscape(stuck_s=10.0, dist=0.15)
    for k in range(31):
        w2.on_pose(k * 0.1, 0.0, -0.3 + 0.01 * k, math.pi / 2)
    for k in range(1, 150):
        w2.on_pose(3.0 + k * 0.1, 0.0, 0.0, 0.0)
    assert w2.should_escape(18.0, True) and not w2.came_from_behind()


def test_escape_direction_moves_away_from_nearest_obstacle():
    """卡住時：從正後方開過來、車後空的 → 倒退；否則往最近障礙物的反方向，那邊要空。"""
    import numpy as np
    from nav.vio_guard import escape_direction
    front = np.array([[0.30, 0.0], [0.30, 0.1]])        # 車頭前 0.09 m（車身前緣 0.21）
    back = np.array([[-0.30, 0.0], [-0.30, -0.1]])
    assert escape_direction(front, (0.0, 0.0), 0.0, 0.15, came_from_behind=True) == -1
    assert escape_direction(front, (0.0, 0.0), 0.0, 0.15, came_from_behind=False) == -1
    assert escape_direction(back, (0.0, 0.0), 0.0, 0.15, came_from_behind=False) == 1
    assert escape_direction(back, (0.0, 0.0), 0.0, 0.15, came_from_behind=True) == 1   # 車後被擋：改往前
    assert escape_direction(np.vstack([front, back]), (0.0, 0.0), 0.0, 0.15, came_from_behind=False) == 0
    assert escape_direction(np.empty((0, 2)), (0.0, 0.0), 0.0, 0.15, came_from_behind=False) == 0


def test_backoff_plan_moves_clear_before_turning():
    """103：重新錨定後離障礙物 < 原地轉需要的距離，先直線移到夠遠的地方；側邊的障礙物前後移不會變遠就不動。"""
    import numpy as np
    from nav.vio_guard import backoff_plan
    front = np.array([[0.25, 0.0], [0.25, 0.05]])          # 車頭前方 0.25 m
    assert backoff_plan(front, (0.0, 0.0), 0.0, 0.32) == (-1, 0.1)
    back = np.array([[-0.25, 0.0]])
    assert backoff_plan(back, (0.0, 0.0), 0.0, 0.32) == (1, 0.1)
    far = np.array([[0.5, 0.0]])
    assert backoff_plan(far, (0.0, 0.0), 0.0, 0.32) == (0, 0.0)
    corner = np.array([[0.20, 0.17]])                       # 左前角旁：倒退讓距離變大
    d, dist = backoff_plan(corner, (0.0, 0.0), 0.0, 0.32)
    assert d == -1 and 0 < dist <= 0.25
    side = np.array([[x, 0.25] for x in np.arange(-1.0, 1.01, 0.05)])   # 長牆在左邊 0.25 m：前後移都一樣近
    assert backoff_plan(side, (0.0, 0.0), 0.0, 0.32) == (0, 0.0)
    boxed = np.vstack([front, back])                        # 前後都有：退一點會撞到後面
    assert backoff_plan(boxed, (0.0, 0.0), 0.0, 0.32)[0] == 0


def test_corner_spin_indices_one_per_corner_in_order():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))
    from collect_driver import build_smooth_path, corner_spin_indices
    route = [(-2.8, -2.8), (-2.8, 2.8), (2.8, 2.8), (2.8, -2.8), (-2.8, -2.8)]
    path = build_smooth_path(route)
    idx = corner_spin_indices(path, route[1:-1])
    assert len(idx) == 3 and idx == sorted(idx) and len(set(idx)) == 3
    for i, c in zip(idx, route[1:-1]):
        assert math.dist(path[i], c) < 0.3      # 圓弧中點離角落約 0.25 m（半徑 0.6 m）


def test_scan_targets_compared_under_current_map_odom():
    """兩次掃描比對之間有其他修正（map → odom 變了），換算成「修正後的 map → odom」後仍判定一致，
    平均修正是相對目前的 map → odom。"""
    import math
    from nav.live_mapper import agreed_correction
    here = np.array([1.0, 0.5])
    true_mo = se3(rot_z(math.radians(2.0)), (0.10, -0.05, 0.0))
    mo_a = se3(np.eye(3), (0.0, 0.0, 0.0))
    mo_b = se3(rot_z(math.radians(1.0)), (0.05, -0.02, 0.0))   # 中間套用了一半的修正
    shift, yaw = agreed_correction([true_mo, true_mo], mo_b, here, 0.06, 2.0)
    p = np.array([*here, 0.0, 1.0])
    expect = (true_mo @ np.linalg.inv(mo_b) @ p)[:2] - here
    assert np.allclose(shift, expect) and math.isclose(yaw, math.radians(1.0), abs_tol=1e-9)
    off = se3(np.eye(3), (0.2, 0.0, 0.0)) @ true_mo
    assert agreed_correction([true_mo, off], mo_a, here, 0.06, 2.0) is None


def test_scan_verdict_uses_inlier_ratio():
    """錨點位置上的深度比對：比例高、修正小 →「符合」（尖度低也可以：看著一面牆）；怎麼移都對不上 →「不符」；點太少 →「無法判斷」。"""
    from mapping.scan_match import MatchResult
    from nav.relocalizer import scan_verdict
    cfg = dict(scan_min_points=40, scan_confirm_ratio=0.7, scan_confirm_m=0.10, scan_confirm_deg=3.0, scan_reject_ratio=0.35)
    flat = dict(score=0.9, score_zero=0.85, min_drop=0.01)
    assert scan_verdict(MatchResult(0.05, -0.03, 0.01, inliers=118, points=127, **flat), cfg) == "符合"
    assert scan_verdict(MatchResult(0.08, -0.43, 0.14, inliers=27, points=202, **flat), cfg) == "不符"
    assert scan_verdict(MatchResult(0.30, 0.0, 0.0, inliers=100, points=127, **flat), cfg) == "無法判斷"
    assert scan_verdict(MatchResult(0.0, 0.0, 0.0, inliers=10, points=12, **flat), cfg) == "無法判斷"
    assert scan_verdict(None, cfg) == "無法判斷"


def _explore_room():
    """6 m 房間（牆已知）、內部已知為 free；右上角 1.5 m 見方是 unknown（建圖圈沒看到），裡面看不到的地方。"""
    res, origin = 0.05, (-3.5, -3.5)
    grid = np.full((140, 140), -1, np.int8)
    grid[10:130, 10:130] = 0
    grid[10:12, 10:130] = grid[128:130, 10:130] = grid[10:130, 10:12] = grid[10:130, 128:130] = 100
    grid[90:128, 90:128] = -1
    return grid, origin, res


def test_visible_unknown_stops_at_walls():
    from nav.explore import visible_unknown
    grid, origin, res = _explore_room()
    near = visible_unknown(grid, (80, 80), res, 2.5, 0.6)
    far = visible_unknown(grid, (20, 20), res, 2.5, 0.6)
    assert near > 100 and far == 0   # 牆外的 unknown 被牆擋住
    open_grid = grid.copy(); open_grid[90:128, 90:128] = 0
    assert visible_unknown(open_grid, (80, 80), res, 2.5, 0.6) == 0


def test_choose_viewpoint_goes_near_unknown_with_spin_clearance():
    import math
    from nav.explore import choose_viewpoint
    grid, origin, res = _explore_room()
    x, y, gain = choose_viewpoint(grid, origin, res, (-2.0, -2.0), [])
    assert gain > 100
    # 到 unknown 區（x、y 在 1.0–2.9）的距離：至少 spin_clear_m（原地轉安全），也不會太遠
    dx, dy = max(1.0 - x, 0.0, x - 2.9), max(1.0 - y, 0.0, y - 2.9)
    assert 0.3 <= math.hypot(dx, dy) <= 1.5
    again = choose_viewpoint(grid, origin, res, (x, y), [(x, y)])
    assert again is None or math.hypot(again[0] - x, again[1] - y) >= 0.6


def test_scan_anchor_candidate_puts_base_at_prior_with_predicted_heading():
    import math
    from nav.relocalizer import cam_heading, scan_anchor_candidate
    # 相機在 base 前方 0.1 m，光軸朝 base 的 +x（光學座標 z → base x）
    r_bc = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
    t_base_cam = se3(r_bc, (0.1, 0.0, 0.2))
    t_odom_base = se3(rot_z(0.4), (0.5, -0.3, 0.0))
    t_odom_cam = t_odom_base @ t_base_cam
    cand = scan_anchor_candidate((1.0, 2.0), t_odom_cam, t_base_cam, predicted=1.2)
    t_map_base = cand @ t_odom_base
    assert np.allclose(t_map_base[:2, 3], (1.0, 2.0))
    assert math.isclose(cam_heading(cand @ t_odom_cam), 1.2, abs_tol=1e-9)


def test_posegraph_corrections_and_interpolation():
    """平面修正：correction2 把 before 移到 after；依時間內插（含角度跨 ±π）。"""
    import math
    from nav.posegraph import correction2, correction_matrix2, interpolate_corrections, wrap
    before, after = np.array([1.0, 2.0, 0.3]), np.array([1.4, 1.7, 0.5])
    c = correction2(before, after)
    m = correction_matrix2(c)
    p = m @ np.array([before[0], before[1], 0.0, 1.0])
    assert np.allclose(p[:2], after[:2]) and math.isclose(wrap(before[2] + c[2]), after[2])
    nodes = np.array([[0.0, 0.0, 0.0, math.pi - 0.1], [10.0, 1.0, -1.0, -math.pi + 0.1]])
    mid = interpolate_corrections(nodes[:, 0], nodes[:, 1:], 5.0)
    assert np.allclose(mid[:2], [0.5, -0.5]) and abs(abs(mid[2]) - math.pi) < 1e-9
    assert np.allclose(interpolate_corrections(nodes[:, 0], nodes[:, 1:], -3.0)[:2], [0.0, 0.0])


def test_posegraph_loop_edge_pulls_middle_back():
    """正方形一圈，VIO 每段航向多偏 4°（漂移不均勻集中在轉彎）：只有里程時中間節點偏很多；
    加上「中途節點對起點附近」的迴環邊與終點的迴環量測後，優化結果比線性分攤更接近真值。"""
    import math
    from nav.posegraph import optimize, rel2
    true = []
    for side in range(4):
        for k in range(5):
            yaw = side * math.pi / 2
            base = [(0, 0), (2, 0), (2, 2), (0, 2)][side]
            true.append(np.array([base[0] + 0.4 * k * math.cos(yaw), base[1] + 0.4 * k * math.sin(yaw), yaw]))
    true.append(np.array([0.0, 0.0, 2 * math.pi]))
    true = np.array(true)
    meas = [rel2(true[k], true[k + 1]) for k in range(len(true) - 1)]
    est = [true[0].copy()]
    for k, m in enumerate(meas):
        m = m.copy()
        if k % 5 == 4:
            m[2] += math.radians(4.0)          # 轉彎時航向誤差
        a = est[-1]
        c, s = math.cos(a[2]), math.sin(a[2])
        est.append(np.array([a[0] + c * m[0] - s * m[1], a[1] + s * m[0] + c * m[1], a[2] + m[2]]))
    est = np.array(est)
    w_odo, w_loop = np.array([1.0, 1.0, 3.0]), np.array([3.0, 3.0, 9.0])
    edges = [(k, k + 1, rel2(est[k], est[k + 1]), w_odo) for k in range(len(est) - 1)]
    edges += [(0, len(est) - 1, rel2(true[0], true[-1]), w_loop),      # 迴環量測：終點回到起點
              (0, 10, rel2(true[0], true[10]), w_loop)]               # 對角那點也看得到起點
    opt = optimize(est.copy(), edges, fixed=0)
    err_est = np.hypot(*(est[:, :2] - true[:, :2]).T).max()
    err_opt = np.hypot(*(opt[:, :2] - true[:, :2]).T).max()
    assert err_opt < 0.5 * err_est


def test_goal_arrow_yaw_ignores_roll_pitch():
    """目標箭頭只取 yaw：四元數帶了 roll / pitch（例如在 Gazebo 傾斜了標記）也只留繞 z 的朝向。"""
    from types import SimpleNamespace
    from scipy.spatial.transform import Rotation
    from nav.goal_marker import yaw_of
    for yaw in (0.0, 1.2, -2.5, 3.1):
        x, y, z, w = Rotation.from_euler("ZYX", [yaw, 0.3, -0.2]).as_quat()
        assert yaw_of(SimpleNamespace(x=x, y=y, z=z, w=w)) == pytest.approx(yaw, abs=1e-9)


def test_evaluate_skips_replaced_goals_and_reports_yaw():
    """互動模式：被新目標取代的不算成敗；指定朝向的目標回報到點朝向誤差。"""
    truth = np.zeros((11, 8))
    truth[:, 0] = np.arange(11.0)
    truth[:, 1] = -2.0
    truth[:, 2] = -2.0
    truth[:, 6], truth[:, 7] = math.sin(0.25), math.cos(0.25)   # yaw 0.5 rad
    goals = [{"goal": [1.0, 1.0], "status": "replaced", "start_s": 0.0, "end_s": 3.0},
             {"goal": [-2.0, -2.0], "goal_yaw": 0.4, "status": "succeeded", "start_s": 3.0, "end_s": 10.0}]
    report = eval_nav.evaluate(truth, MANIFEST, goals, stride=1)
    assert report["goals_total"] == 1 and report["goals_replaced"] == 1 and report["goals_succeeded"] == 1
    assert report["goals"][0]["yaw_error_deg"] == pytest.approx(math.degrees(0.1), abs=0.1)


def test_goal_marker_node_constructs(tmp_path):
    """GoalMarker 節點建得起來（屬性名稱不能和 rclpy Node 的唯讀屬性撞名，例如 handle），一開始就寫出空的結果檔。"""
    import json
    import rclpy
    from nav.goal_marker import GoalMarker
    rclpy.init()
    try:
        node = GoalMarker(tmp_path / "goals.json", "/sim/goal_arrow")
        assert json.loads((tmp_path / "goals.json").read_text())["results"] == []
        node.destroy_node()
    finally:
        rclpy.try_shutdown()


def test_live_mapper_registered_write():
    """map_write registered（更新紀錄 055）：比對通過的那張用修正後的位姿寫（牆畫在修正後的位置）；沒對準過不寫；
    write_hold_s 內沿用同一個修正；位姿幾乎沒變（靜止）不重複寫。"""
    import rclpy
    from nav.live_mapper import LiveMapper
    from nav.slam_tf_bridge import se3
    rclpy.init()
    try:
        node = LiveMapper()
        node.map_write, node.scan_mode = "registered", 2
        fx = 100.0
        node.intrinsics = (fx, fx, 32.0, 24.0)
        node.mapper.lock_known()          # 凍結（known）之後
        depth = np.full((48, 64), 2.0, np.float32)   # 正前方 2 m 一面牆
        r_opt = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)   # 相機光學座標：z 朝前（世界 +x）
        t_cam = se3(r_opt, (0.0, 0.0, 0.3))
        base = se3(np.eye(3), (0.0, 0.0, 0.0))
        node.write_registered(depth, t_cam, base, None, 10.0)
        assert node.mapper.frames == 0 and node.stats["unverified"] == 1   # 沒對準過：不寫
        node.write_registered(depth, t_cam, base, se3(np.eye(3), (0.5, 0.0, 0.0)), 10.5)
        assert node.mapper.frames == 0           # 對準修正 0.5 m > write_reg_max_m：不當成對準
        reg = se3(np.eye(3), (0.1, 0.0, 0.0))   # 比對說位姿要往 +x 移 0.1 m
        node.write_registered(depth, t_cam, base, reg, 11.0)
        assert node.mapper.frames == 1 and node.reg_mapper.frames == 1   # 對準過的也進比對用的導航層
        grid = node.mapper.grid()
        col = lambda x: int(np.floor((x - node.spec.origin_xy[0]) / node.spec.resolution))
        assert (grid[:, col(2.1)] == 100).sum() >= 5      # 牆在 x = 0.1 + 2.0
        assert not (grid[:, col(1.99)] == 100).any()      # 不在估計位姿算出的 x = 2.0
        node.write_registered(depth, t_cam, base, None, 11.5)   # 0.5 s 後、位姿沒變：靜止略過
        assert node.mapper.frames == 1 and node.stats["still"] == 1
        moved = se3(r_opt, (0.3, 0.0, 0.3))
        node.write_registered(depth, moved, base, None, 12.5)   # 2 s 內沿用修正
        assert node.mapper.frames == 2
        node.write_registered(depth, se3(r_opt, (0.6, 0.0, 0.3)), base, None, 14.0)   # 超過 write_hold_s
        assert node.mapper.frames == 2
        node.map_write, node.verified_t = "registered_verified", 14.5
        node.write_registered(depth, se3(r_opt, (0.9, 0.0, 0.3)), base, None, 15.0)   # 位姿確認過：用估計位姿寫地圖
        assert node.mapper.frames == 3 and node.reg_mapper.frames == 2              # 但不進導航層
        node.destroy_node()
    finally:
        rclpy.try_shutdown()


def test_live_mapper_waits_for_anchor_after_reanchor():
    """重新錨定（/slam/anchored False → True）後 anchor_settle_s 內時間戳的深度直接丟掉、不查 TF（更新紀錄 084：
    slam_tf_bridge 下一則 odom 才發新的 map → odom，第一張會畫在差 5 m 的地方）；之後的照常等 TF。"""
    import rclpy
    from builtin_interfaces.msg import Time as TimeMsg
    from std_msgs.msg import Bool
    from nav.live_mapper import LiveMapper
    rclpy.init()
    try:
        node = LiveMapper()
        node.intrinsics = (100.0, 100.0, 32.0, 24.0)
        depth = np.full((48, 64), 2.0, np.float32)
        now = lambda: node.get_clock().now().nanoseconds * 1e-9
        stamp = lambda t: TimeMsg(sec=int(t), nanosec=int((t % 1) * 1e9))
        node.on_anchored(Bool(data=True))            # 本來就錨定著：不算重新錨定
        assert node.settle_until == -math.inf
        node.on_anchored(Bool(data=False))
        node.latest_depth = (depth, stamp(now() - 0.2))
        node.integrate_latest()
        assert node.latest_depth is not None          # 沒錨定：留著不處理
        node.on_anchored(Bool(data=True))
        assert node.anchored and abs(node.settle_until - (now() + node.anchor_settle_s)) < 0.5
        node.integrate_latest()                        # 0.2 s 前的那張：丟掉，不留著等 TF
        assert node.latest_depth is None and node.stats["settle"] == 1 and node.stats["tf_skipped"] == 0
        node.latest_depth = (depth, stamp(node.settle_until + 0.1))
        node.integrate_latest()                        # 之後的：照常查 TF（測試裡沒有 TF，留著下次再試）
        assert node.latest_depth is not None and node.stats["settle"] == 1
        node.destroy_node()
    finally:
        rclpy.try_shutdown()


def test_goal_marker_snaps_blocked_goal_to_nearest_free_cell():
    """互動目標檢查（061）：可停的目標不動；落在障礙 / 膨脹核心就移到 0.6 m 內最近的已知可通行格子；附近都被擋就不送。"""
    import numpy as np
    from nav import goal_marker as gm
    grid = np.zeros((40, 40), np.int8)            # 0.05 m/格，原點 (0, 0)：2 × 2 m
    grid[:, 20:] = 100                            # x ≥ 1.0 m 是牆
    grid[:, 17:20] = 99                           # 膨脹核心
    assert gm.snap_goal(grid, (0.0, 0.0), 0.05, 0.5, 1.0) == (0.5, 1.0, 0.0)
    x, y, d = gm.snap_goal(grid, (0.0, 0.0), 0.05, 1.2, 1.0)
    assert x < 0.85 and abs(y - 1.0) < 0.05 and 0.3 < d <= 0.6
    assert gm.snap_goal(grid, (0.0, 0.0), 0.05, 1.8, 1.0) is None          # 牆裡太深，0.6 m 內沒有可停的位置
    grid[:, :17] = -1
    assert gm.snap_goal(grid, (0.0, 0.0), 0.05, 1.2, 1.0) is None          # 旁邊只有未知格，不移過去
    assert gm.snap_goal(grid, (0.0, 0.0), 0.05, 0.3, 1.0) == (0.3, 1.0, 0.0)   # 目標本身在未知區可以


def test_manual_recovery_holds_still_until_vio_back_then_forwards_capped_teleop():
    """090：recovery_motion=manual 時 VIO 沒回來就停車、不轉；回來 release_s 後才轉發遙控，限速，指令太舊就停。"""
    from nav.vio_guard import manual_recovery_command
    op = (99.9, 0.25, 0.8)   # 遙控全速前進＋轉彎
    args = (2.0, op, 0.5, 0.12, 0.5)
    assert manual_recovery_command(100.0, None, *args) == (0.0, 0.0)          # VIO 還沒回來
    assert manual_recovery_command(100.0, 99.0, *args) == (0.0, 0.0)          # 回來才 1 s
    assert manual_recovery_command(100.0, 97.0, *args) == (0.12, 0.5)         # 放行、限速
    assert manual_recovery_command(100.0, 97.0, 2.0, (99.0, 0.25, 0.8), 0.5, 0.12, 0.5) == (0.0, 0.0)   # 指令 1 s 前，太舊
    assert manual_recovery_command(100.0, 97.0, 2.0, None, 0.5, 0.12, 0.5) == (0.0, 0.0)                # 沒有遙控
    assert manual_recovery_command(100.0, 97.0, 2.0, (99.9, -0.05, -0.2), 0.5, 0.12, 0.5) == (-0.05, -0.2)  # 倒退、反轉不變


def test_lap_graph_break_keeps_reanchor_error_at_the_jump():
    """092：重新錨定錯了 1 m（第 3 個關鍵幀起整段偏 +1 m），迴環量測說終點要往 −x 移 1 m。斷開 2 → 3 的相鄰邊時
    修正集中在跳點之後（前段幾乎不動、後段整段 −1 m）；不斷開時會攤到前段。"""
    from types import SimpleNamespace
    import numpy as np
    from nav.posegraph import lap_graph, pose2

    def kf(x, trav):
        t = np.eye(4); t[0, 3] = x
        return SimpleNamespace(t_map_cam=t, keypoints=None, descriptors=None, points_map=None, traveled=trav)
    true_x = np.arange(10) * 0.5
    est_x = true_x + np.where(np.arange(10) >= 3, 1.0, 0.0)
    kfs = [kf(x, i * 0.5) for i, x in enumerate(est_x)]
    last = np.array([est_x[-1] + 0.5, 0.0, 0.0])
    last_corr = np.array([true_x[-1] + 0.5, 0.0, 0.0])
    br, _ = lap_graph(kfs, None, last, last_corr, vio_gate=False, breaks=[3])
    no, _ = lap_graph(kfs, None, last, last_corr, vio_gate=False)
    assert abs(br[2, 0] - est_x[2]) < 0.05                 # 前段不動
    assert np.allclose(br[3:10, 0], true_x[3:10], atol=0.05)   # 後段整段修回來
    assert abs(no[2, 0] - est_x[2]) > 0.1                  # 不斷開：前段也被拉動


def test_view_travel():
    """開機定位窄視角（100）：視角之間車子位置的最大距離。"""
    from nav.relocalizer import view_travel
    assert view_travel([]) == 0.0
    assert view_travel([(0.0, 0.0), None, (0.3, 0.4), (0.1, 0.0)]) == 0.5


def test_explore_turn_counter_full_circle():
    """探索原地轉（102）：累加朝向變化，跨過 ±180° 也連續；轉滿一圈 = 2π。"""
    import math
    from nav.explore import TurnCounter
    c = TurnCounter()
    yaws = [math.atan2(math.sin(a), math.cos(a)) for a in [i * 0.3 for i in range(22)]]   # 0 → 6.3 rad
    for y in yaws:
        total = c.update(y)
    assert abs(total - 6.3) < 1e-9
    c2 = TurnCounter()
    for y in [3.0, -3.0, -2.5]:   # 3.0 → -3.0 是往正方向轉 0.28 rad
        t2 = c2.update(y)
    assert abs(t2 - (2 * math.pi - 6.0 + 0.5)) < 1e-9


def test_relocalizer_counts_lap_on_strong_start_match():
    """112：外觀迴環對到出發點附近（第一個關鍵幀後 2 m 內）、內點 ≥ 100 才算一圈；中途經過出發點的弱匹配不算；同一次回來只算一次。"""
    from types import SimpleNamespace
    from nav.relocalizer import Relocalizer
    kfs = [SimpleNamespace(traveled=t, nav=False) for t in (1.2, 1.7, 2.6, 4.0, 8.0)]
    sent = []
    fake = SimpleNamespace(keyframes=kfs, laps=0, last_lap_traveled=None,
                           cfg={"lap_start_window_m": 2.0, "lap_min_inliers": 100, "loop_min_gap_m": 3.0},
                           laps_pub=SimpleNamespace(publish=lambda m: sent.append(m.data)),
                           get_logger=lambda: SimpleNamespace(info=lambda *_: None))
    count = lambda traveled, matched: Relocalizer.count_lap(fake, SimpleNamespace(traveled=traveled), matched)
    count(8.8, [(kfs[0], 43)])            # 中途經過出發點附近，內點少
    count(10.0, [(kfs[4], 300)])          # 內點多但不是出發點附近
    assert fake.laps == 0
    count(26.8, [(kfs[0], 177)])
    count(27.4, [(kfs[1], 415)])          # 同一次回來
    assert fake.laps == 1
    count(51.0, [(kfs[2], 260)])          # 1.2 + 2.0 = 3.2 m 內
    assert fake.laps == 2 and sent == [1, 2]


def test_loop_drift_limit_grows_with_lap_length():
    from nav.relocalizer import loop_drift_limit
    assert loop_drift_limit(2.0, 0.06, 20.0) == 2.0            # 一圈短：固定下限
    assert abs(loop_drift_limit(2.0, 0.06, 51.6) - 3.096) < 1e-9   # rs11 兩圈 51.6 m：2.20 m 的量測要能接受
    assert loop_drift_limit(2.0, 0.06, 51.6) > 2.20


def test_lap_region_mask_keeps_inside_and_near_path():
    from nav.explore import lap_region_mask
    path = [(0.0, 0.0), (4.0, 0.0), (4.0, 2.0), (0.0, 2.0), (0.0, 0.0)] * 2   # 4 × 2 m 繞兩圈（重疊不能挖空圈內）
    m = lap_region_mask((120, 160), (-2.0, -2.0), 0.05, path, 1.0)
    cell = lambda x, y: m[int((y + 2.0) / 0.05), int((x + 2.0) / 0.05)]
    assert cell(2.0, 1.0)          # 圈內
    assert cell(4.8, 1.0)          # 圈外 0.8 m
    assert not cell(5.5, 1.0)      # 圈外 1.5 m
    assert not cell(2.0, 3.6)


def test_loaded_map_survives_rollback():
    """140：載入地圖包時留的快照（時間 -inf）讓 VIO 失效回滾不會把載入的地圖清掉。"""
    from nav.live_mapper import GridSpec, MapHistory, MapperParams, OccupancyMapper

    mapper = OccupancyMapper(GridSpec(0.05, (-1.0, -1.0), (40, 40)), MapperParams())
    mapper.logodds[:], mapper.frames = -1.0, 2824
    history = MapHistory(10.0)
    history.maybe_snapshot(mapper, -math.inf, 0)
    history.maybe_snapshot(mapper, 100.0, 0)
    mapper.logodds[:], mapper.frames = 5.0, 3000
    history.rollback(mapper, [], 50.0, (100.0, 100.0, 80.0, 60.0), 0.1)
    assert mapper.frames == 2824 and (mapper.logodds == -1.0).all()


def test_input_hold_waits_for_stalled_sensors():
    """145：感測器資料停住時停車等待，回來後再給緩衝時間；停太久就不再等。"""
    from nav.vio_guard import InputHold

    h = InputHold(stale_s=1.0, grace_s=3.0, max_s=30.0)
    assert not h.update(0.0)                      # 還沒收過資料：不判斷
    h.add("imu", 0.0); h.add("cam", 0.0)
    assert not h.update(0.9)
    h.add("imu", 2.0)
    assert h.update(2.0)                          # 只有相機停住也算
    h.add("imu", 4.0); h.add("cam", 4.0)
    assert h.update(4.0)
    h.add("imu", 6.5); h.add("cam", 6.5)
    assert h.update(6.9)                          # 回來後 3 s 內繼續等
    h.add("imu", 7.0); h.add("cam", 7.0)
    assert not h.update(7.1)
    assert h.update(9.0) and not h.update(40.0)   # 停超過 30 s：交回原本的判定
