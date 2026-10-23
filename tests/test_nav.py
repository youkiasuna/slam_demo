import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import eval_nav  # noqa: E402
from nav.slam_tf_bridge import map_from_global, matrix_to_quat, quat_to_matrix, rot_z, se3, yaw_of  # noqa: E402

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
