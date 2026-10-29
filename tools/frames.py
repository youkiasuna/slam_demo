"""車上各感測器之間的固定座標轉換（依場景清單）。

base_link：x 前、y 左、z 上。IMU 軸向與 base_link 相同。
相機光學座標（REP 103）：x 右、y 下、z 前；camera_pitch_deg 正值為朝下。
"""

from __future__ import annotations

import math

import numpy as np

R_BASE_OPTICAL = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)


def rot_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _se3(r: np.ndarray, p) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = r, p
    return t


def t_base_imu(manifest: dict) -> np.ndarray:
    return _se3(np.eye(3), manifest["imu"]["xyz_in_base"])


def t_base_camera(manifest: dict) -> np.ndarray:
    r = rot_y(math.radians(manifest["camera"]["pitch_deg"])) @ R_BASE_OPTICAL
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
