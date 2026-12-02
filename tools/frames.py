"""車上各感測器之間的固定座標轉換（依場景清單）。

base_link：x 前、y 左、z 上。IMU 軸向與 base_link 相同。
相機光學座標（REP 103）：x 右、y 下、z 前；camera_pitch_deg 正值為朝下。
實車清單（hw/make_car_manifest.py）另有 camera.rpy_in_base_deg：camera_link（x 前、y 左、z 上）相對 base_link 的
roll / pitch / yaw（度，ZYX），有就用它、沒有就只用 pitch_deg（模擬）。
"""

from __future__ import annotations

import math

import numpy as np

R_BASE_OPTICAL = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)


def rot_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """R = Rz(yaw) · Ry(pitch) · Rx(roll)（URDF 的 rpy）。"""
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _se3(r: np.ndarray, p) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = r, p
    return t


def t_base_imu(manifest: dict) -> np.ndarray:
    """IMU 資料座標 → base_link。橋接已把晶片轉成車身軸向，預設只有平移；
    imu.data_yaw_deg（075）：錄到的 IMU 資料其實繞 z 轉了這麼多（車身 = Rz(data_yaw) · 資料），給舊錄影修正用。"""
    yaw = math.radians(manifest["imu"].get("data_yaw_deg", 0.0))
    return _se3(rot_rpy(0.0, 0.0, yaw), manifest["imu"]["xyz_in_base"])


def t_base_camera(manifest: dict) -> np.ndarray:
    rpy = manifest["camera"].get("rpy_in_base_deg")
    r_link = rot_rpy(*(math.radians(v) for v in rpy)) if rpy is not None else rot_y(math.radians(manifest["camera"]["pitch_deg"]))
    r = r_link @ R_BASE_OPTICAL
    return _se3(r, manifest["camera_xyz_in_base"])


def t_base_camera_right(manifest: dict) -> np.ndarray:
    """雙目右相機的光學座標：左相機光學座標沿自己的 x（朝右）平移基線（更新紀錄 056）。"""
    return t_base_camera(manifest) @ _se3(np.eye(3), (manifest["stereo"]["baseline_m"], 0, 0))


def t_imu_camera(manifest: dict, right: bool = False) -> np.ndarray:
    """相機光學座標 → IMU 座標（Kalibr 的 T_imu_cam、ORB-SLAM3 的 T_b_c1）。right=True 為雙目的右相機。"""
    t_base_cam = t_base_camera_right(manifest) if right else t_base_camera(manifest)
    return np.linalg.inv(t_base_imu(manifest)) @ t_base_cam


def t_base_sensor(manifest: dict, sensor: str) -> np.ndarray:
    if sensor == "base":
        return np.eye(4)
    if sensor == "imu":
        return t_base_imu(manifest)
    if sensor == "camera":
        return t_base_camera(manifest)
    raise ValueError(f"未知的感測器：{sensor}")
