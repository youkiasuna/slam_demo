import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))
import generate_world as gw  # noqa: E402


def _generate(tmp_path, **kwargs):
    manifest = gw.generate_world(tmp_path / "world", **kwargs)
    world = ET.parse(manifest["files"]["sdf"]).getroot().find("world")
    return manifest, world


def test_same_seed_is_reproducible(tmp_path):
    a = gw.generate_world(tmp_path / "a", seed=5)
    b = gw.generate_world(tmp_path / "b", seed=5)
    assert a["obstacles"] == b["obstacles"]
    assert Path(a["files"]["sdf"]).read_text() == Path(b["files"]["sdf"]).read_text()


def test_loop_layout_keeps_corridor_clear(tmp_path):
    for seed in range(10):
        manifest = gw.generate_world(tmp_path / f"s{seed}", seed=seed)
        for o in manifest["obstacles"]:
            assert not gw._in_loop_corridor(o["x"], o["y"], o["sx"], o["sy"])


def test_imu_noise_matches_rate(tmp_path):
    manifest, world = _generate(tmp_path, imu_rate_hz=200.0)
    sensor = world.find("./model[@name='rover']/link[@name='base_link']/sensor[@name='imu']")
    assert sensor.find("update_rate").text == "200"
    gyro = float(sensor.find("imu/angular_velocity/x/noise/stddev").text)
    expected = gw.MPU6050_NOISE["gyro_noise_density"] * math.sqrt(200.0)
    assert gyro == pytest.approx(expected, rel=1e-4)
    assert manifest["imu"]["gyro_stddev"] == pytest.approx(expected)


def test_imu_mount_is_consistent_between_sdf_and_urdf(tmp_path):
    manifest, world = _generate(tmp_path, imu_mount="phone")
    pose = world.find("./model[@name='rover']/link[@name='base_link']/sensor[@name='imu']/pose").text
    assert [float(v) for v in pose.split()[:3]] == pytest.approx(gw.CAMERA_XYZ)
    urdf = ET.parse(manifest["files"]["urdf"]).getroot()
    origin = urdf.find("./joint[@name='imu_joint']/origin").get("xyz")
    assert [float(v) for v in origin.split()] == pytest.approx(gw.CAMERA_XYZ)


def test_camera_intrinsics_follow_fov(tmp_path):
    manifest, _ = _generate(tmp_path, camera_width=640, camera_hfov_rad=1.2)
    cam = manifest["camera"]
    assert cam["fx"] == pytest.approx(320 / math.tan(0.6))
    assert cam["cx"] == 320 and cam["cy"] == 240


def test_no_depth_removes_depth_sensor(tmp_path):
    _, world = _generate(tmp_path, with_depth=False)
    assert world.find(".//sensor[@name='depth_camera']") is None
    assert world.find(".//sensor[@name='rgb_camera']") is not None


def test_stereo_adds_right_camera(tmp_path):
    manifest, world = _generate(tmp_path, stereo_baseline_m=0.065, camera_rate_hz=15.0)
    link = world.find("./model[@name='rover']/link[@name='camera_link']")
    left, right = link.find("sensor[@name='rgb_camera']"), link.find("sensor[@name='rgb_camera_right']")
    assert right.find("topic").text == "/camera_right/image"
    assert [float(v) for v in right.find("pose").text.split()] == pytest.approx([0, -0.065, 0, 0, 0, 0])
    for tag in ("update_rate", "camera/horizontal_fov", "camera/image/width", "camera/noise/stddev"):
        assert right.find(tag).text == left.find(tag).text
    assert manifest["stereo"]["baseline_m"] == 0.065
    urdf = ET.parse(manifest["files"]["urdf"]).getroot()
    assert urdf.find("./joint[@name='camera_right_optical_joint']/origin").get("xyz").split()[1] == "-0.065"
    mono, mono_world = _generate(tmp_path / "mono")
    assert mono["stereo"] is None and mono_world.find(".//sensor[@name='rgb_camera_right']") is None


def test_texture_can_be_disabled(tmp_path):
    textured, _ = _generate(tmp_path / "t", texture=True)
    plain, _ = _generate(tmp_path / "p", texture=False)
    assert textured["texture_patches"] > 300
    assert plain["texture_patches"] == 0


def test_manifest_is_valid_json(tmp_path):
    manifest, _ = _generate(tmp_path)
    loaded = json.loads((tmp_path / "world.json").read_text(encoding="utf-8"))
    assert loaded["seed"] == manifest["seed"]


@pytest.mark.parametrize("kwargs", [
    {"layout": "maze"}, {"imu_mount": "head"}, {"obstacles": 99},
    {"imu_rate_hz": 10}, {"start_xy_yaw": (3.9, 0.0, 0.0)},
])
def test_rejects_invalid_arguments(tmp_path, kwargs):
    with pytest.raises(ValueError):
        gw.generate_world(tmp_path / "bad", **kwargs)


def test_goal_marker_hidden_from_robot_cameras(tmp_path):
    """互動模式的目標標記：在出生點前方，visual 有 visibility_flags，兩個機器人相機的 visibility_mask 不含那個位元。"""
    import xml.etree.ElementTree as ET
    m = gw.generate_world(tmp_path / "world", seed=3, goal_marker=True)
    root = ET.parse(m["files"]["sdf"]).getroot()
    flags = {int(v.find("visibility_flags").text) for v in root.findall(".//model[@name='goal_marker']//visual")}
    masks = [int(c.text) for c in root.findall(".//model[@name='rover']//sensor/camera/visibility_mask")]
    assert flags == {gw.MARKER_VISIBILITY_FLAG} and len(masks) == 2
    assert all(mask & gw.MARKER_VISIBILITY_FLAG == 0 for mask in masks)
    assert "goal_marker_xy" in m
    names = {v.get("name") for v in root.findall(".//model[@name='goal_marker']//visual")}
    assert names == {"disk", "shaft", "head_l", "head_r"}   # 圓盤是位置、箭頭是朝向（更新紀錄 053）
    plain = gw.generate_world(tmp_path / "plain", seed=3)
    assert ET.parse(plain["files"]["sdf"]).getroot().find(".//model[@name='goal_marker']") is None


def test_texture_density_keeps_subset_of_same_patches(tmp_path):
    """稀疏紋理（059）：保留比例約等於 density，留下的色塊位置與大小和 density 1 的完全相同；障礙物不變。"""
    full, wf = _generate(tmp_path / "full", seed=3)
    sparse, ws = _generate(tmp_path / "sparse", seed=3, texture_density=0.2)
    assert sparse["obstacles"] == full["obstacles"]
    assert 0.12 < sparse["texture_patches"] / full["texture_patches"] < 0.28
    poses = lambda w: {(v.find("pose").text, v.find("geometry/box/size").text) for v in w.iter("visual") if v.get("name", "").startswith("tex_")}
    assert poses(ws) and poses(ws) <= poses(wf)
    with pytest.raises(ValueError):
        _generate(tmp_path / "bad", texture_density=0.0)


def test_real_layout_rectangles_cover_mask_exactly():
    import numpy as np
    from real_layout import rectangles, simplify
    rng = np.random.default_rng(0)
    mask = rng.random((12, 15)) < 0.4
    mask[3:7, 2:9] = True
    cover = np.zeros(mask.shape, int)
    for r0, c0, nr, nc in rectangles(mask):
        cover[r0:r0 + nr, c0:c0 + nc] += 1
    assert (cover == mask).all()          # 不重疊、剛好蓋滿
    line = np.column_stack([np.linspace(0, 1, 11), np.zeros(11)])
    line[5, 1] = 0.3
    assert simplify(line, 0.05) == [0, 4, 5, 6, 10]
