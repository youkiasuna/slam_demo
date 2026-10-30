"""手機相機內參與去畸變（實車準備）。

phone_bridge 在來源就把影像去畸變，之後所有節點（OpenVINS、live_mapper、relocalizer、深度網路）都當成無畸變的針孔相機，
只用 camera_info 的 K；hw/make_car_manifest.py 用同一個函式算出去畸變後的內參寫進 OpenVINS 設定。
沒有校正（phone_camera.yaml 只有 hfov_deg_guess）或解析度和校正時不同時，用水平視角估計、不去畸變。
"""

from __future__ import annotations

import math

import cv2
import numpy as np


class CameraModel:
    def __init__(self, cfg: dict, width: int, height: int):
        self.width, self.height = width, height
        calibrated = cfg.get("width") == width and cfg.get("height") == height and float(cfg.get("fx", 0.0)) > 0.0
        dist = np.array(cfg.get("distortion", [0.0] * 5) if calibrated else [0.0] * 5, np.float64)
        self.calibrated = calibrated
        if calibrated:
            self.k_raw = np.array([[cfg["fx"], 0.0, cfg["cx"]], [0.0, cfg["fy"], cfg["cy"]], [0.0, 0.0, 1.0]])
        else:
            f = width / 2 / math.tan(math.radians(cfg.get("hfov_deg_guess", 66.0)) / 2)
            self.k_raw = np.array([[f, 0.0, width / 2], [0.0, f, height / 2], [0.0, 0.0, 1.0]])
        self.maps = None
        self.k = self.k_raw
        if np.any(np.abs(dist) > 1e-9):
            # alpha 0：去畸變後只留全部有效的像素（邊緣不會有黑邊），內參跟著改
            self.k, _ = cv2.getOptimalNewCameraMatrix(self.k_raw, dist, (width, height), 0.0, (width, height))
            self.maps = cv2.initUndistortRectifyMap(self.k_raw, dist, None, self.k, (width, height), cv2.CV_16SC2)

    @property
    def intrinsics(self) -> tuple[float, float, float, float]:
        """去畸變後的 (fx, fy, cx, cy)。"""
        return float(self.k[0, 0]), float(self.k[1, 1]), float(self.k[0, 2]), float(self.k[1, 2])

    def rectify(self, img: np.ndarray) -> np.ndarray:
        if self.maps is None:
            return img
        return cv2.remap(img, self.maps[0], self.maps[1], cv2.INTER_LINEAR)
