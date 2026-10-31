"""實車校正工具（更新紀錄 062）：都用答案已知的合成資料。"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from hw import calib_cam_imu as cci  # noqa: E402
from hw import calib_imu as ci  # noqa: E402
from hw import calib_wheels as cw  # noqa: E402
from hw.car_yaml import update_car_yaml, update_text  # noqa: E402
from frames import R_BASE_OPTICAL, rot_rpy  # noqa: E402


def test_car_yaml_update_keeps_comments_and_checks_keys(tmp_path):
    src = (ROOT / "hw" / "car.yaml").read_text(encoding="utf-8")
    path = tmp_path / "car.yaml"
    path.write_text(src, encoding="utf-8")
    update_car_yaml(path, {"imu.gyro_noise_density": 3.1e-4, "track_width": 0.27, "imu.axes": "-y,x,z",
                           "camera.rpy_in_base_deg": [0.5, 9.8, -1.0], "esp32.min_duty": 0.31})
    car = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert car["imu"]["gyro_noise_density"] == pytest.approx(3.1e-4)
    assert car["track_width"] == 0.27 and car["imu"]["axes"] == "-y,x,z" and car["esp32"]["min_duty"] == 0.31
    assert car["camera"]["rpy_in_base_deg"] == [0.5, 9.8, -1.0]
    assert car["imu"]["accel_noise_density"] == yaml.safe_load(src)["imu"]["accel_noise_density"]   # 沒指定的不動
    text = path.read_text(encoding="utf-8")
    assert "# 左右輪胎中心距" in text and "# MPU6050" in text                                     # 註解留著
    assert len(text.splitlines()) == len(src.splitlines())
    assert (tmp_path / "car.yaml.bak").read_text(encoding="utf-8") == src
    with pytest.raises(KeyError):
        update_text(src, {"imu.gyro_nosie_density": 1.0})


def _synthetic_rates(r_cb, td, full, seed=0, n=1500, dt=0.05):
    """陀螺儀 200 Hz、相機每 dt 一段；ω_c = R_cb · ω_b(t + td) + 雜訊。"""
    rng = np.random.default_rng(seed)
    tg = np.arange(0, n * dt + 2, 0.005)
    w = np.zeros((len(tg), 3))
    w[:, 2] = 0.8 * np.sin(0.7 * tg) + 0.4 * np.sin(2.3 * tg + 1)
    if full:
        w[:, 0] = 0.5 * np.sin(1.1 * tg + 0.3)
        w[:, 1] = 0.5 * np.sin(1.7 * tg + 2.0)
    cum = np.vstack([np.zeros(3), np.cumsum(0.5 * (w[1:] + w[:-1]) * 0.005, axis=0)])
    t0 = np.arange(1.0, 1.0 + n * dt, dt)
    t1 = t0 + dt
    wb = cci.gyro_means(tg, cum, t0, t1, td)
    wc = wb @ r_cb.T + rng.normal(0, 0.01, wb.shape)
    return t0, t1, wc, tg, cum


@pytest.mark.parametrize("full", [True, False])
def test_cam_imu_recovers_time_offset_and_mount(full):
    r_bc_true = rot_rpy(math.radians(1.5), math.radians(12.0), math.radians(-2.0) if full else 0.0) @ R_BASE_OPTICAL
    prior = (rot_rpy(0, 0, 0) @ R_BASE_OPTICAL).T
    t0, t1, wc, tg, cum = _synthetic_rates(r_bc_true.T, -0.035, full)
    r = cci.estimate(t0, t1, wc, tg, cum, prior)
    assert r["full"] == full
    assert r["td"] == pytest.approx(-0.035, abs=0.002)
    rpy = cci.rpy_of(r["r_cb"].T @ R_BASE_OPTICAL.T)
    assert rpy[1] == pytest.approx(12.0, abs=0.3) and rpy[0] == pytest.approx(1.5, abs=0.3)
    if full:
        assert rpy[2] == pytest.approx(-2.0, abs=0.3)
    else:
        assert rpy[2] == pytest.approx(0.0, abs=0.3)    # 平面行駛時 yaw 沿用原本的設定


def test_allan_white_noise_density():
    fs, n_true = 200.0, 2.6e-4
    x = np.random.default_rng(1).normal(0, n_true * math.sqrt(fs), int(600 * fs))
    p = ci.noise_params(*ci.allan_deviation(x, fs))
    assert p["white_noise_density"] == pytest.approx(n_true, rel=0.05)


def test_imu_axes_detects_rotated_chip():
    """晶片實際裝成 晶片 x 朝左、晶片 y 朝後（正確字串 "-y,x,z"），car.yaml 卻寫 "x,y,z"。"""
    fs = 200.0
    t = np.arange(0, 12, 1 / fs)
    up_body, fwd_acc, yaw = np.zeros((len(t), 3)), np.zeros(len(t)), np.zeros(len(t))
    up_body[:, 2] = 9.81
    fwd_acc[(t >= 3) & (t < 3.5)] = 0.8
    yaw[(t >= 6) & (t < 10)] = 1.0
    acc_body = up_body + np.stack([fwd_acc, 0 * t, 0 * t], axis=1)
    gyro_body = np.stack([0 * t, 0 * t, yaw], axis=1)
    m_true = ci.axes_matrix("-y,x,z")            # 車身 = M · 晶片
    acc_chip, gyro_chip = acc_body @ m_true, gyro_body @ m_true     # 晶片 = Mᵀ · 車身（列向量寫法）
    t_cmd = np.arange(0, 12, 0.05)
    v_cmd = np.where((t_cmd >= 3) & (t_cmd < 4), 0.2, 0.0)
    w_cmd = np.where((t_cmd >= 6) & (t_cmd < 10), 1.0, 0.0)
    d = ci.detect_axes(t, acc_chip, gyro_chip, t_cmd, v_cmd, w_cmd)       # 目前設定 x,y,z：錄到的就是晶片軸
    c = np.vstack([d["e_fwd"], np.cross(d["e_up"], d["e_fwd"]), d["e_up"]])
    assert ci.axes_string(c @ ci.axes_matrix("x,y,z")) == "-y,x,z"
    assert (c @ d["turn"])[2] > 0.9


def test_wheel_radius_and_track():
    cpr, r_true, b_eff = 1320.0, 0.034, 0.31
    t = np.arange(0, 20, 0.02)
    # 直線：2 s 靜止後 0.25 m/s 開 12 s
    v = np.where((t > 2) & (t < 14), 0.25, 0.0)
    s = np.cumsum(v) * 0.02
    ticks = np.stack([s, s], axis=1) * cpr / (2 * math.pi * r_true)
    t_imu = np.arange(0, 20, 0.005)
    wz = np.full(len(t_imu), 0.003)                  # 只有 bias
    res = cw.calibrate_radius(t, np.round(ticks), t_imu, wz, distance=float(s[-1]), cpr=cpr)
    assert res["wheel_radius_m"] == pytest.approx(r_true, rel=0.002)
    assert abs(res["heading_change_deg"]) < 1
    # 原地轉：左轉 6 s、停 1 s、右轉 6 s，各 1.2 rad/s
    w = np.where((t > 2) & (t < 8), 1.2, 0.0) - np.where((t > 9) & (t < 15), 1.2, 0.0)
    arc = np.cumsum(w * b_eff / 2) * 0.02
    ticks = np.stack([-arc, arc], axis=1) * cpr / (2 * math.pi * r_true)
    wz = np.interp(t_imu, t, w) + 0.003
    res = cw.calibrate_track(t, np.round(ticks), t_imu, wz, r_true, cpr)
    assert [s_["direction"] for s_ in res["segments"]] == ["left", "right"]
    assert res["track_effective_m"] == pytest.approx(b_eff, rel=0.02)


def test_fake_esp32_motor_model_defaults_unchanged():
    from hw.fake_esp32 import FakeEsp32
    fake = FakeEsp32(port=0)
    fake.wheels = (0.4, -0.2)
    assert (fake.wheel_speed(0), fake.wheel_speed(1)) == pytest.approx((0.2, -0.1))     # 預設：duty × max_wheel_speed
    fake2 = FakeEsp32(port=0, min_duty=0.2, right_gain=0.9)
    fake2.wheels = (0.6, 0.1)
    assert fake2.target_speed(0) == pytest.approx(0.25) and fake2.target_speed(1) == 0.0   # 死區內不轉
    fake.sock.close()
    fake2.sock.close()


def test_openvins_config_gets_time_offset(tmp_path):
    from make_openvins_config import write_config
    m = {"camera": {"width": 640, "height": 480, "fx": 500, "fy": 500, "cx": 320, "cy": 240, "rate_hz": 20,
                    "pitch_deg": 0, "rpy_in_base_deg": [0, 0, 0], "time_offset_s": -0.031},
         "camera_xyz_in_base": [0.18, 0, 0.16],
         "imu": {"xyz_in_base": [0, 0, 0.08], "rate_hz": 200, "gyro_noise_density": 2.6e-4, "accel_noise_density": 1.2e-2},
         "openvins_set": 'num_pts=300 histogram_method="CLAHE"'}
    write_config(m, tmp_path, overrides={"num_pts": "250"})
    cam0 = yaml.safe_load((tmp_path / "kalibr_imucam_chain.yaml").read_text().replace("%YAML:1.0", ""))["cam0"]
    assert cam0["timeshift_cam_imu"] == pytest.approx(-0.031)
    est = yaml.safe_load((tmp_path / "estimator_config.yaml").read_text().replace("%YAML:1.0", ""))
    assert est["num_pts"] == 250 and est["histogram_method"] == "CLAHE"     # car.yaml 的當底、命令列蓋過去


def test_car_yaml_string_with_quotes_round_trips(tmp_path):
    path = tmp_path / "car.yaml"
    path.write_text((ROOT / "hw" / "car.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    update_car_yaml(path, {"openvins_set": 'up_msckf_sigma_px=2 histogram_method="CLAHE"'})
    assert yaml.safe_load(path.read_text(encoding="utf-8"))["openvins_set"] == 'up_msckf_sigma_px=2 histogram_method="CLAHE"'


def test_tune_score():
    from tune_openvins import score
    s = score({"real": True, "path_length_m": 10.5, "end_to_start_m": 0.21, "end_to_start_pct_of_path": 2.0},
              {"closed_loop": True, "path_length_m": 10.0})
    assert s["scale_err_pct"] == 5.0 and s["primary"] == pytest.approx(7.0)
    assert score({"ate_se3_m": 0.1, "scale": 0.98}, {})["primary"] == 0.1
