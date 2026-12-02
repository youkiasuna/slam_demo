"""地板視覺里程計（tools/floor_odom.py，075）：用已知位姿合成地板畫面，檢查速度、轉速與鏡頭偏移的換算；IMU 轉軸；評估工具的地板比例與陀螺儀零點。"""

import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from floor_odom import FloorGeometry, FloorOdometry  # noqa: E402
from imu_rotate import rotate_z  # noqa: E402

RES = 0.002   # 地板紋理每個像素 2 mm
rng = np.random.default_rng(0)
TEX = cv2.GaussianBlur((rng.random((3000, 3000)) * 255).astype(np.uint8), (0, 0), 2.0)
TEX = cv2.normalize(TEX, None, 0, 255, cv2.NORM_MINMAX)


def render(g: FloorGeometry, cam_xy, cam_yaw, size=(640, 480)) -> np.ndarray:
    """鏡頭（地面投影）在世界的位置 / 朝向 → 合成畫面；地平線以上填灰色。世界原點在紋理中間偏下。"""
    w, h = size
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    gr = g.to_ground(np.c_[u.ravel(), v.ravel()])
    c, s = math.cos(cam_yaw), math.sin(cam_yaw)
    X = cam_xy[0] + c * gr[:, 0] - s * gr[:, 1]
    Y = cam_xy[1] + s * gr[:, 0] + c * gr[:, 1]
    col = (1500 - Y / RES).reshape(h, w).astype(np.float32)      # 左 = 紋理往左
    row = (2500 - X / RES).reshape(h, w).astype(np.float32)      # 前 = 紋理往上
    col[~np.isfinite(col)] = -1
    row[~np.isfinite(row)] = -1
    return cv2.remap(TEX, col, row, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=128)


def geom(cam_x=0.0, cam_y=0.0) -> FloorGeometry:
    return FloorGeometry(489.8, 491.6, 310.3, 240.8, math.radians(3.0), 0.12, cam_x, cam_y)


def test_forward_and_turn():
    g = geom()
    odo = FloorOdometry(g)
    assert odo.update(render(g, (0.0, 0.0), 0.0), 10.0) is None
    st = odo.update(render(g, (0.02, 0.0), 0.03), 10.1)       # 0.1 s 前進 2 cm、左轉 0.03 rad
    assert st is not None and st.inliers >= 30
    assert abs(st.v_fwd - 0.2) < 0.01 and abs(st.v_lat) < 0.01
    assert abs(st.yaw_rate - 0.3) < 0.02
    assert abs(st.t_mid - 10.05) < 1e-9


def test_spin_about_base_gives_zero_speed():
    """原地轉（繞 base_link 原點）：鏡頭在車身前 0.195、左 0.065 m，鏡頭本身有線速度，換到車身中心要接近 0。"""
    g = geom(0.195, 0.065)
    odo = FloorOdometry(g)
    phi = 0.05
    cam = lambda a: ((math.cos(a) * 0.195 - math.sin(a) * 0.065), (math.sin(a) * 0.195 + math.cos(a) * 0.065))
    odo.update(render(g, cam(0.0), 0.0), 0.0)
    st = odo.update(render(g, cam(phi), phi), 0.1)
    assert st is not None
    assert abs(st.yaw_rate - 0.5) < 0.03
    assert abs(st.v_fwd) < 0.01 and abs(st.v_lat) < 0.01


def test_static_and_gap():
    g = geom()
    odo = FloorOdometry(g)
    img = render(g, (0.0, 0.0), 0.0)
    odo.update(img, 1.0)
    st = odo.update(img, 1.067)
    assert st is not None and abs(st.v_fwd) < 1e-3 and abs(st.yaw_rate) < 1e-3
    assert odo.update(img, 2.0) is None          # 中間斷超過 max_dt 不輸出


def test_imu_rotate_matches_manifest_yaw():
    """錄到的前進加速度在 y（晶片 Y 朝前）：轉 −90° 後在 x。"""
    x, y, z = rotate_z((0.0, 0.5, 9.8), math.radians(-90))
    assert abs(x - 0.5) < 1e-9 and abs(y) < 1e-9 and z == 9.8


def test_eval_floor_compare():
    """VIO 前 10 s 和地板一致、之後變 2 倍：比例中位數、0.67–1.5 倍內比例、第一次超出時間。"""
    from eval_real_vio import floor_compare
    t = np.arange(0.0, 20.0, 0.05)
    speed = np.where(t < 10, 0.2, 0.4)                 # VIO 速度
    x = np.concatenate([[0.0], np.cumsum(speed[:-1] * 0.05)])
    p = np.c_[x, np.zeros_like(x), np.zeros_like(x)]
    ft = np.arange(0.0, 20.0, 1 / 15)
    floor = np.c_[ft, np.full_like(ft, 1 / 15), np.full_like(ft, 0.2), np.zeros_like(ft), np.zeros((len(ft), 3))]
    r = floor_compare(t, p, floor)
    assert abs(r["floor_path_m"] - 4.0) < 0.05
    assert r["vio_floor_first_out_s"] == 10.0
    assert 45 <= r["vio_floor_in_band_pct"] <= 55
    assert r["vio_floor_ratio_median"] in (1.0, 1.5, 2.0)
    # 全程一致時比例剛好 1（視窗端點內插，不會少算）
    r1 = floor_compare(t, np.c_[np.arange(len(t)) * 0.01, np.zeros((len(t), 2))], floor)
    assert r1["vio_floor_ratio_median"] == 1.0 and r1["vio_floor_in_band_pct"] == 100.0 and r1["vio_floor_first_out_s"] is None


def test_eval_gyro_bias_from_still_periods():
    from eval_real_vio import gyro_bias
    t = np.arange(0.0, 30.0, 0.005)
    cmd_t = np.arange(0.0, 30.0, 0.1)
    v = np.where((cmd_t > 10) & (cmd_t < 20), 0.2, 0.0)
    cmd = np.c_[cmd_t, v, np.zeros_like(v)]
    gz = -0.012 + np.where((t > 10) & (t < 20), 0.5, 0.0)                # 動的時候在轉
    b = gyro_bias(np.c_[t, gz], cmd, 0.0, 30.0)
    assert b is not None and abs(b + 0.012) < 1e-9
