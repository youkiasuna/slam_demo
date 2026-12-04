import math
import sys
from pathlib import Path

import numpy as np
import pytest
from evo.core.trajectory import PoseTrajectory3D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "sim"))
import collect_driver as cd  # noqa: E402
import eval_slam  # noqa: E402
import generate_world as gw  # noqa: E402
import frames  # noqa: E402
import make_openvins_config as mo  # noqa: E402


def _square_traj(scale=1.0, offset=(0.0, 0.0, 0.0), yaw0=0.0, n=600):
    t = np.linspace(0, 60, n)
    poses = []
    for k in range(n):
        s = 4 * 2.0 * k / n  # 2 m 邊長的正方形走一圈
        side, frac = int(s // 2.0) % 4, (s % 2.0)
        corners = [(0, 0), (2, 0), (2, 2), (0, 2), (0, 0)]
        (x0, y0), (x1, y1) = corners[side], corners[side + 1]
        x, y = x0 + (x1 - x0) * frac / 2, y0 + (y1 - y0) * frac / 2
        yaw = math.atan2(y1 - y0, x1 - x0)
        c, si = math.cos(yaw0), math.sin(yaw0)
        p = np.eye(4)
        p[:3, :3] = [[math.cos(yaw + yaw0), -math.sin(yaw + yaw0), 0], [math.sin(yaw + yaw0), math.cos(yaw + yaw0), 0], [0, 0, 1]]
        p[:3, 3] = (scale * (c * x - si * y) + offset[0], scale * (si * x + c * y) + offset[1], offset[2])
        poses.append(p)
    return PoseTrajectory3D(poses_se3=poses, timestamps=t)


def test_perfect_estimate_has_zero_error():
    truth = _square_traj()
    est = _square_traj(offset=(5, -3, 1), yaw0=0.7)  # 不同座標系，但形狀一樣
    report, _ = eval_slam.evaluate(truth, est, head_align_s=15, gap_s=0.5)
    assert report["ate_se3_m"] < 1e-6
    assert report["scale"] == pytest.approx(1.0, abs=1e-6)
    assert report["end_error_m"] < 1e-6
    assert report["gaps"]["count"] == 0
    assert report["availability"] == pytest.approx(1.0, abs=0.01)


def test_scale_error_is_detected():
    report, _ = eval_slam.evaluate(_square_traj(), _square_traj(scale=0.8), head_align_s=15, gap_s=0.5)
    assert report["scale"] == pytest.approx(1 / 0.8, rel=1e-3)
    assert report["ate_se3_m"] > 0.05
    assert report["ate_sim3_m"] < 1e-3


def test_to_base_frame_removes_sensor_offset():
    truth = _square_traj()
    sensor = PoseTrajectory3D(
        poses_se3=[p @ np.block([[np.eye(3), np.array([[0.18], [0], [0.16]])], [np.zeros((1, 3)), np.ones((1, 1))]])
                   for p in truth.poses_se3],
        timestamps=truth.timestamps.copy())
    t_base_sensor = np.eye(4)
    t_base_sensor[:3, 3] = (0.18, 0.0, 0.16)
    base = eval_slam.to_base_frame(sensor, t_base_sensor)
    assert np.allclose(base.positions_xyz, truth.positions_xyz)


def test_camera_to_imu_axes(tmp_path):
    manifest = gw.generate_world(tmp_path / "w", imu_mount="chassis")
    t = frames.t_imu_camera(manifest)
    r = t[:3, :3]
    assert np.allclose(r @ [0, 0, 1], [1, 0, 0])   # 相機前方 = 車頭
    assert np.allclose(r @ [1, 0, 0], [0, -1, 0])  # 相機右方 = 車的右側
    assert np.allclose(r @ [0, 1, 0], [0, 0, -1])  # 相機下方 = 地面
    assert np.allclose(t[:3, 3], np.subtract(gw.CAMERA_XYZ, gw.IMU_MOUNTS["chassis"]))


def test_camera_pitch_points_camera_down(tmp_path):
    manifest = gw.generate_world(tmp_path / "w", camera_pitch_deg=20)
    forward = frames.t_imu_camera(manifest)[:3, :3] @ [0, 0, 1]
    assert forward[2] == pytest.approx(-math.sin(math.radians(20)))


def test_openvins_config_files(tmp_path):
    manifest = gw.generate_world(tmp_path / "w", imu_rate_hz=60)
    mo.write_config(manifest, tmp_path / "ov")
    imu = (tmp_path / "ov" / "kalibr_imu_chain.yaml").read_text()
    assert "update_rate: 60.0" in imu
    assert "rostopic: /imu/data" in imu
    est = (tmp_path / "ov" / "estimator_config.yaml").read_text()
    assert str(tmp_path / "ov" / "timing.txt") in est
    assert "max_cameras: 1" in est and "try_zupt: true" in est
    assert "[1, 0, 0]" in imu.split("Ta:")[1].split("R_IMUtoACC")[0]
    # 場景清單帶的模擬 IMU 前進軸比例會寫進 Ta（更新紀錄 026）；舊清單沒有這個欄位時不補償
    mo.write_config({**manifest, "imu": {**manifest["imu"], "accel_scale": [1.07, 1.0, 1.0]}}, tmp_path / "ov2")
    assert "[1.07, 0, 0]" in (tmp_path / "ov2" / "kalibr_imu_chain.yaml").read_text().split("Ta:")[1]
    mo.write_config({**manifest, "imu": {k: v for k, v in manifest["imu"].items() if k != "accel_scale"}}, tmp_path / "ov3")
    assert "[1, 0, 0]" in (tmp_path / "ov3" / "kalibr_imu_chain.yaml").read_text().split("Ta:")[1]


def test_openvins_stereo_config(tmp_path):
    manifest = gw.generate_world(tmp_path / "w", stereo_baseline_m=0.065)
    mo.write_config(manifest, tmp_path / "ov", stereo=True)
    est = (tmp_path / "ov" / "estimator_config.yaml").read_text()
    assert "use_stereo: true" in est and "max_cameras: 2" in est
    chain = (tmp_path / "ov" / "kalibr_imucam_chain.yaml").read_text()
    assert "rostopic: /camera_right/image_raw" in chain and "cam_overlaps: [0]" in chain
    # 右相機在左相機右邊 0.065 m：IMU 座標（x 前、y 左）裡 y 少 0.065，其餘相同
    left, right = frames.t_imu_camera(manifest), frames.t_imu_camera(manifest, right=True)
    assert np.allclose(right[:3, :3], left[:3, :3])
    assert np.allclose(right[:3, 3] - left[:3, 3], [0, -0.065, 0])
    with pytest.raises(ValueError):
        mo.write_config(gw.generate_world(tmp_path / "mono"), tmp_path / "ov_mono", stereo=True)


def test_segment_scale_finds_collapse():
    t = np.arange(0, 60, 0.1)
    ref = np.stack([0.1 * t, np.zeros_like(t), np.zeros_like(t)], axis=1)   # 等速 0.1 m/s
    speed = np.where((t >= 20) & (t < 30), 0.04, 0.1)                       # 20–30 s 估成 0.4 倍
    est = np.stack([np.concatenate([[0], np.cumsum(speed[:-1] * 0.1)]), np.zeros_like(t), np.zeros_like(t)], axis=1)
    seg = eval_slam.segment_scale(t, ref, est)
    assert seg["windows"] == 5 and seg["collapse_windows"] == 1 and seg["blowup_windows"] == 0
    assert seg["min_ratio"] == pytest.approx(0.4, abs=0.02)
    assert seg["median_abs_err"] < 0.02
    assert eval_slam.segment_scale(t, ref, 3 * est)["blowup_windows"] == 4   # 塌縮那段 × 3 = 1.2，不算暴衝


def test_wheel_encoder_quantizes_ticks():
    import wheel_encoder as we
    assert we.ticks(2 * math.pi - 1e-9, 40) == 39 and we.ticks(-1e-9, 40) == -1
    # 脈衝 → 速度用實車的 TickSpeed（060）：一圈 1320 脈衝、0.5 s 轉一圈 → v = 2π r / 0.5；原地轉左右抵消
    ts = we.TickSpeed(1320, 0.065, window_s=0.5, period_s=0.0)
    ts.add(0.0, 0, 0)
    assert ts.add(0.5, 1320, 1320) == pytest.approx((0.25, 2 * math.pi * 0.065 / 0.5))
    ts = we.TickSpeed(1320, 0.065, window_s=0.1, period_s=0.0)
    ts.add(0.0, 0, 0)
    assert ts.add(0.1, 10, -10)[1] == 0.0


def test_openvins_wheel_override(tmp_path):
    mo.write_config(gw.generate_world(tmp_path / "w"), tmp_path / "ov", overrides={"use_wheel": "true"})
    assert "use_wheel: true # 覆蓋" in (tmp_path / "ov" / "estimator_config.yaml").read_text()


def test_openvins_wheel_window_follows_encoder_window():
    # run_openvins.sh 依測速視窗放寬 wheel_window；直接拿腳本裡那行 awk 來跑（20 格碼盤 0.5 s → 0.3，預設 0.1 s 不覆蓋）
    import subprocess
    script = (Path(__file__).resolve().parents[1] / "scripts" / "run_openvins.sh").read_text()
    line = next(s for s in script.splitlines() if s.strip().startswith('ww="$(awk'))
    def ww(w):
        return subprocess.run(["bash", "-c", f"OV_WHEEL_WINDOW={w}; {line.strip()}; echo \"$ww\""],
                              capture_output=True, text=True, check=True).stdout.strip()
    assert float(ww(0.5)) == pytest.approx(0.3)
    assert ww(0.1) == ""


def test_vio_faults_reads_last_count(tmp_path):
    import summarize_nav_bench as snb
    assert snb.vio_faults(tmp_path) is None
    (tmp_path / "vio_guard.log").write_text("[INFO] [1.0] [vio_guard]: 失效次數 1，正常導航中…\n"
                                            "[INFO] [2.0] [vio_guard]: 失效次數 3，正常導航中啟用靜止提示 0 次\n")
    assert snb.vio_faults(tmp_path) == 3


def test_driver_helpers():
    assert cd.wrap(3 * math.pi) == pytest.approx(math.pi)
    assert cd.world_to_frame((1, 1), (1, 1, 0)) == pytest.approx((0, 0))
    assert cd.world_to_frame((0, 1), (0, 0, math.pi / 2)) == pytest.approx((1, 0))
    assert cd.lookahead_point((0, 0), (4, 0), (1, 0.3), 0.5) == pytest.approx((1.5, 0))
    assert cd.lookahead_point((0, 0), (4, 0), (3.9, 0), 0.5) == pytest.approx((4, 0))
    speeds = [cd.speed_profile(t / 10) for t in range(200)]
    assert min(speeds) >= cd.MIN_LINEAR - 1e-9 and max(speeds) <= cd.MAX_LINEAR + 1e-9


def test_camera_pose_converts_to_base(tmp_path):
    manifest = gw.generate_world(tmp_path / "w", camera_pitch_deg=10, imu_mount="phone")
    truth = _square_traj()
    t_bc = frames.t_base_camera(manifest)
    cam = PoseTrajectory3D(poses_se3=[p @ t_bc for p in truth.poses_se3], timestamps=truth.timestamps.copy())
    base = eval_slam.to_base_frame(cam, frames.t_base_sensor(manifest, "camera"))
    assert np.allclose([p for p in base.poses_se3], [p for p in truth.poses_se3], atol=1e-9)


def test_orbslam3_config(tmp_path):
    import make_orbslam3_config as mc
    manifest = gw.generate_world(tmp_path / "w", imu_rate_hz=200, camera_rate_hz=20)
    text = mc.write_config(manifest, tmp_path / "orb" / "settings.yaml").read_text()
    assert 'File.version: "1.0"' in text
    assert "Camera.fps: 20" in text and "IMU.Frequency: 200.0" in text
    data = text.split("data: [")[1].split("]")[0]
    m = np.array([float(v) for v in data.split(",")]).reshape(4, 4)
    assert np.allclose(m, frames.t_imu_camera(manifest), atol=1e-8)


def test_smooth_path_rounds_corners():
    route = [(-2.8, -2.8), (-2.8, 2.8), (2.8, 2.8), (2.8, -2.8), (-2.8, -2.8)]
    path = cd.build_smooth_path(route)
    steps = [math.dist(a, b) for a, b in zip(path, path[1:])]
    assert max(steps) < 0.08                      # 點間距均勻
    assert path[0] == route[0] and math.dist(path[-1], route[-1]) < 1e-9
    # 圓弧不經過中間轉角本身，最近距離 = r(√2 - 1)
    nearest = min(math.dist(p, (-2.8, 2.8)) for p in path)
    assert nearest == pytest.approx(cd.ARC_RADIUS_M * (math.sqrt(2) - 1), abs=0.03)
    # 所有點都在走廊內（離路線中心線不超過 0.3 m）
    assert all(min(abs(abs(x) - 2.8), abs(abs(y) - 2.8)) < 0.3 for x, y in path)


def test_path_lookahead_progresses():
    path = [(x * 0.05, 0.0) for x in range(100)]
    idx, target = cd.path_lookahead(path, 0, (1.0, 0.1), 0.5)
    assert idx == 20
    assert target[0] == pytest.approx(1.5, abs=0.06)


def test_availability_counts_late_start():
    truth = _square_traj()
    est = _square_traj()
    half = PoseTrajectory3D(poses_se3=est.poses_se3[300:], timestamps=est.timestamps[300:])
    report, _ = eval_slam.evaluate(truth, half, head_align_s=15, gap_s=0.5)
    assert report["availability"] == pytest.approx(0.5, abs=0.02)


def test_fault_injector_jitter_keeps_order():
    import numpy as np

    from fault_injector import jittered

    t = np.arange(0, 2_000_000_000, 5_000_000, dtype=np.int64)   # 200 Hz、2 秒
    out = jittered(t, 5.0, np.random.default_rng(0))
    assert np.diff(out).min() >= 0.1 * 5_000_000 - 1   # 至少名目間隔的 10%
    assert 3.0 < np.std(out - t) / 1e6 < 7.0


def test_calibrate_camera_recovers_synthetic_intrinsics():
    import cv2

    from calibrate_camera import board_points, calibrate, detect

    w, h, cols, rows, sq = 640, 480, 9, 6, 0.03
    k = np.array([[500.0, 0, 322.0], [0, 500.0, 238.0], [0, 0, 1]])
    # 棋盤格貼圖：每格 40 像素，外圍留一格白邊
    px = 40
    tex = np.full(((rows + 3) * px, (cols + 3) * px), 255, np.uint8)
    for i in range(rows + 1):
        for j in range(cols + 1):
            if (i + j) % 2 == 0:
                tex[(i + 1) * px:(i + 2) * px, (j + 1) * px:(j + 2) * px] = 0
    # 貼圖像素 → 棋盤座標（公尺）：內角點 (0,0) 在貼圖 (2px, 2px)
    tex_to_board = np.array([[sq / px, 0, -2 * sq], [0, sq / px, -2 * sq], [0, 0, 1]])
    rng = np.random.default_rng(0)
    corners = []
    for _ in range(15):
        rvec = rng.normal(0, 0.35, 3)
        tvec = np.array([rng.uniform(-0.15, 0.0), rng.uniform(-0.1, 0.0), rng.uniform(0.45, 0.7)])
        r, _ = cv2.Rodrigues(rvec)
        hom = k @ np.column_stack([r[:, 0], r[:, 1], tvec]) @ tex_to_board
        img = cv2.warpPerspective(tex, hom, (w, h), borderValue=255)
        c = detect(img, cols, rows)
        if c is not None:
            corners.append(c)
    assert len(corners) >= 10
    res = calibrate(corners, cols, rows, sq, (w, h))
    assert res["fx"] == pytest.approx(500.0, rel=0.01)
    assert res["cx"] == pytest.approx(322.0, abs=3.0)
    assert res["rms_px"] < 0.5 and res["worst_view_px"] < 0.5   # 每張的誤差也要算對（曾經因為形狀廣播算成 ~100 px）
    assert board_points(cols, rows, sq)[-1, 0] == pytest.approx(8 * sq)
    # 加一張偵測錯的視角（角點順序打亂）：calibrate_robust 剔除它，結果和乾淨的一樣
    from calibrate_camera import calibrate_robust
    bad = corners[0][rng.permutation(len(corners[0]))]
    res_bad = calibrate(corners + [bad], cols, rows, sq, (w, h))
    res_rob = calibrate_robust(corners + [bad], cols, rows, sq, (w, h))
    assert res_bad["rms_px"] > 1.0
    assert res_rob["dropped_views"] == [len(corners)]
    assert res_rob["rms_px"] < 0.5 and res_rob["fx"] == pytest.approx(500.0, rel=0.01)


def test_interior_goals_avoid_obstacles_and_corridor():
    from interior_goals import clearance_map, pick_goals

    manifest = {"seed": 0, "room_half_m": 4.0, "start_xy_yaw": [-2.8, -2.8, 1.57],
                "loop_route_world": [[-2.8, -2.8], [-2.8, 2.8], [2.8, 2.8], [2.8, -2.8], [-2.8, -2.8]],
                "obstacles": [{"x": 0.0, "y": 0.0, "sx": 1.0, "sy": 1.0}, {"x": 1.2, "y": -1.2, "sx": 0.6, "sy": 0.6}]}
    goals = pick_goals(manifest, n=3, min_clearance=0.6)
    assert len(goals) == 4 and goals[-1] == [-2.8, -2.8]          # 最後回到出發點
    xx, yy, d = clearance_map(manifest)
    for x, y in goals[:3]:
        assert max(abs(x), abs(y)) < 2.8 - 0.7 - 0.3 + 1e-6       # 在走廊內側
        assert d.flat[np.argmin(np.hypot(xx - x, yy - y))] >= 0.6 - 1e-6
    a, b, c = (np.array(g) for g in goals[:3])
    assert min(np.linalg.norm(a - b), np.linalg.norm(a - c), np.linalg.norm(b - c)) >= 1.5


def test_goals_record_world_seed_and_run_nav_sim_rejects_mismatch(tmp_path, monkeypatch):
    """interior_goals 的輸出記下場景種子；run_nav_sim.sh 的 SEED 和目標檔不同時，建輸出目錄前就停（exit 4）。
    057–084 的批次腳本沒傳 SEED，每一輪都在 seed 42 的場景跑別的種子的目標（更新紀錄 085）。"""
    import json
    import subprocess
    import interior_goals
    manifest = {"seed": 3, "room_half_m": 4.0, "start_xy_yaw": [-2.8, -2.8, 1.57],
                "loop_route_world": [[-2.8, -2.8], [-2.8, 2.8], [2.8, 2.8], [2.8, -2.8], [-2.8, -2.8]],
                "obstacles": [{"x": 0.0, "y": 0.0, "sx": 1.0, "sy": 1.0}]}
    (tmp_path / "w.json").write_text(json.dumps(manifest))
    goals_file = tmp_path / "goals.json"
    monkeypatch.setattr(sys, "argv", ["ig", "--manifest", str(tmp_path / "w.json"), "--out", str(goals_file)])
    interior_goals.main()
    assert json.loads(goals_file.read_text())["seed"] == 3
    name = f"pytest_seed_mismatch_{tmp_path.name}"
    env = {**__import__("os").environ, "SEED": "42", "GOALS": str(goals_file), "RUN_NAME": name}
    r = subprocess.run(["bash", str(ROOT / "scripts" / "run_nav_sim.sh")], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 4 and "seed 3" in r.stderr
    assert not list((ROOT / "outputs" / "nav").glob(name + "_*"))   # 沒有建輸出目錄


def test_camera_degrade_rolling_shutter_and_blur():
    """手機相機劣化（061）：不轉、關掉雜訊與 JPEG 時影像不變；左轉時上下兩端的列往相反方向偏（捲簾快門），
    模糊只在橫向（垂直的邊不受影響）。"""
    import numpy as np
    import camera_degrade as cd
    img = np.zeros((60, 80, 3), np.uint8)
    img[:, 40:] = 255                                            # 一條垂直的邊
    img[30:, :, 1] = 128                                         # 一條水平的邊（綠色通道）
    p = dict(cd.PHONE, noise=0, jpeg=0, dt_s=0, jitter_s=0)
    rng = np.random.default_rng(0)
    assert np.array_equal(cd.degrade(img, 0.0, 0.0, 100.0, 100.0, p, rng), img)
    rs = cd.degrade(img, 2.0, 0.0, 100.0, 100.0, dict(p, exposure_s=0.0), rng)
    edge = lambda row: int(np.argmax(rs[row, :, 0] > 127))
    assert edge(0) < 40 < edge(59)                              # 早曝光的上端偏左、晚曝光的下端偏右
    bl = cd.degrade(img, 2.0, 0.0, 100.0, 100.0, dict(p, readout_s=0.0), rng)
    assert 0 < bl[10, 40, 0] < 255 and np.array_equal(bl[:, 5, 1], img[:, 5, 1])


def test_camera_degrade_noise_all_channels_and_saturation():
    """065：雜訊改用 cv2.randn 後三個通道都要有雜訊（多通道時 randn 只給第一個通道），標準差約等於設定，飽和截斷，同種子結果相同。"""
    import numpy as np
    import camera_degrade as cd
    img = np.full((120, 160, 3), 128, np.uint8)
    img[:10] = 254
    img[10:20] = 1
    p = {**cd.PHONE, "readout_s": 0, "exposure_s": 0, "jpeg": 0, "noise": 2.5}
    out = cd.degrade(img, 0.0, 0.0, 467.7, 467.7, p, np.random.default_rng(3)).astype(int)
    d = out[20:] - 128
    assert all(abs(d[..., c].std() - 2.5) < 0.15 for c in range(3))
    assert out[:10].max() == 255 and out[10:20].min() == 0
    again = cd.degrade(img, 0.0, 0.0, 467.7, 467.7, p, np.random.default_rng(3)).astype(int)
    assert (out == again).all()


def test_camera_degrade_spec_last_wins():
    """067：覆蓋參數整串給 spec，同一個鍵出現兩次取最後一個（以前各給一個 -p，先 noise:=0 再 noise:=2.5 時 ROS 保留 0），
    值一律是 float，打錯的鍵直接報錯；節點實際用到的就是解析結果。"""
    import rclpy
    import camera_degrade as cd
    zero = "exposure_s=0 readout_s=0 jpeg=0 noise=0 dt_s=0 jitter_s=0"
    assert cd.parse_spec(f"phone {zero} noise=2.5") == {"exposure_s": 0.0, "readout_s": 0.0, "jpeg": 0.0, "noise": 2.5, "dt_s": 0.0, "jitter_s": 0.0}
    assert cd.parse_spec("phone") == {}
    with pytest.raises(ValueError):
        cd.parse_spec("phone nosie=1")
    rclpy.init(args=["--ros-args", "-p", f"spec:=phone {zero} dt_s=0.03", "-p", "noise:=0", "-p", "noise:=2.5"])
    try:
        node = cd.CameraDegrade()
        assert node.p["dt_s"] == 0.03 and node.p["exposure_s"] == 0.0 and node.p["noise"] == 0.0   # spec 蓋過個別的 -p
        node.pool.shutdown()
        node.destroy_node()
    finally:
        rclpy.try_shutdown()


def test_export_frames_driving_mask():
    """實車錄影只取開車那段：影格前後 margin 內有非零 /cmd_vel 才留；中間停很久的那段也會被拿掉。"""
    from export_frames import driving_mask
    s = 1_000_000_000
    cmd = np.array([10, 10.5, 11, 50, 51]) * s          # 兩段開車：10–11 s、50–51 s
    frames = np.array([0, 6.5, 8, 12, 14.5, 30, 47, 52, 60]) * s
    assert driving_mask(frames, cmd, 3.0).tolist() == [False, False, True, True, False, False, True, True, False]
    assert not driving_mask(frames, np.array([], np.int64), 3.0).any()


def test_eval_nav_map_relative_uses_map_records(tmp_path, monkeypatch):
    """相對地圖誤差的地圖偏移用 lap_records.npz（地圖實際用的位置 + 迴環修正），不用 slam_base.tum（更新紀錄 084：
    建圖圈中 VIO 重啟時 odom 重設，slam_base.tum 跳幾公尺，舊做法把地圖算成偏好幾公尺）。"""
    import json
    import eval_nav_map_relative as em
    t = np.arange(0.0, 20.0, 0.5)
    truth_xy = np.c_[0.1 * t, np.zeros_like(t)]                  # 真值沿 x 走 2 m
    tum = lambda xy: np.c_[t, xy, np.zeros(len(t)), np.zeros((len(t), 3)), np.ones(len(t))]
    np.savetxt(tmp_path / "truth.tum", tum(truth_xy))
    odom = truth_xy.copy(); odom[t >= 10] += [0.5, 0.0]           # 第 10 s VIO 重啟：odom 座標差 0.5 m
    np.savetxt(tmp_path / "slam_base.tum", tum(odom))
    (tmp_path / "world.json").write_text(json.dumps({"start_xy_yaw": [0.0, 0.0, 0.0]}))
    goals = [{"goal": [1.5, 0.0], "status": "succeeded", "start_s": 20.0, "end_s": 15.0}]   # 停在目標上（真值 15 s）
    (tmp_path / "goals_log.json").write_text(json.dumps({"results": goals}))
    monkeypatch.setattr(sys, "argv", ["em", "--run", str(tmp_path)])
    em.main()
    old = json.loads((tmp_path / "eval_nav_map_relative.json").read_text())
    assert old["map_source"] == "slam_base" and abs(old["goals"][0]["map_offset_m"] - 0.5) < 0.01   # 舊做法：假的偏移
    rec_xy = truth_xy + [0.0, 0.1]                                 # 地圖用的位置：整段偏 0.1 m
    loop = {"keyframes": [[0.0, 0.0, 0.0, 0.0], [19.5, 0.0, -0.05, 0.0]]}   # 迴環修正：結尾往 −y 0.05 m
    np.savez(tmp_path / "lap_records.npz", xy=rec_xy, dist=0.1 * t, stamps=t, loop=np.array(json.dumps(loop)))
    em.main()
    new = json.loads((tmp_path / "eval_nav_map_relative.json").read_text())
    g = new["goals"][0]
    assert new["map_source"] == "lap_records"
    assert abs(g["map_offset_m"] - (0.1 - 0.05 * 15.0 / 19.5)) < 0.01   # 修正在 15 s 內插：0.1 − 0.038
    assert abs(g["map_relative_error_m"] - g["map_offset_m"]) < 0.01    # 停在真值目標上：誤差 = 地圖偏移


def test_run_nav_sim_timeouts_kill_after_term():
    """ros2 CLI 收到 TERM 不一定會結束（086：ros2 topic pub --once 100% CPU 空轉 70 分鐘，timeout 一直等），
    run_nav_sim 裡給 ros2 / 長時間 python 的 timeout 都要帶 -k（TERM 後補 KILL）；外層 run_stereo_nav 也是"""
    import re
    for name in ("run_nav_sim.sh", "run_stereo_nav.sh"):
        text = (ROOT / "scripts" / name).read_text(encoding="utf-8")
        calls = [l for l in text.splitlines()
                 if re.search(r"\btimeout\s+(-k\s+\d+\s+)?\d+\s+(ros2|python nav/explore|bash scripts/run_nav_sim)", l)
                 and not l.lstrip().startswith("#")]
        assert calls, name
        for line in calls:
            assert re.search(r"\btimeout\s+-k\s+\d+\s+\d+", line), f"{name}: {line.strip()}"
