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
    base = eval_slam.to_base_frame(sensor, (0.18, 0.0, 0.16))
    assert np.allclose(base.positions_xyz, truth.positions_xyz)


def test_camera_to_imu_axes(tmp_path):
    manifest = gw.generate_world(tmp_path / "w", imu_mount="chassis")
    t = mo.camera_to_imu(manifest)
    r = t[:3, :3]
    assert np.allclose(r @ [0, 0, 1], [1, 0, 0])   # 相機前方 = 車頭
    assert np.allclose(r @ [1, 0, 0], [0, -1, 0])  # 相機右方 = 車的右側
    assert np.allclose(r @ [0, 1, 0], [0, 0, -1])  # 相機下方 = 地面
    assert np.allclose(t[:3, 3], np.subtract(gw.CAMERA_XYZ, gw.IMU_MOUNTS["chassis"]))


def test_camera_pitch_points_camera_down(tmp_path):
    manifest = gw.generate_world(tmp_path / "w", camera_pitch_deg=20)
    forward = mo.camera_to_imu(manifest)[:3, :3] @ [0, 0, 1]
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


def test_driver_helpers():
    assert cd.wrap(3 * math.pi) == pytest.approx(math.pi)
    assert cd.world_to_frame((1, 1), (1, 1, 0)) == pytest.approx((0, 0))
    assert cd.world_to_frame((0, 1), (0, 0, math.pi / 2)) == pytest.approx((1, 0))
    assert cd.lookahead_point((0, 0), (4, 0), (1, 0.3), 0.5) == pytest.approx((1.5, 0))
    assert cd.lookahead_point((0, 0), (4, 0), (3.9, 0), 0.5) == pytest.approx((4, 0))
    speeds = [cd.speed_profile(t / 10) for t in range(200)]
    assert min(speeds) >= cd.MIN_LINEAR - 1e-9 and max(speeds) <= cd.MAX_LINEAR + 1e-9
