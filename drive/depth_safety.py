"""單目深度 → 前方障礙距離（更新紀錄 072）：自動駕駛的安全層，也可以單獨當「往空的地方走」的避障駕駛。

尺度：深度模型在實車畫面上的公尺尺度偏大（2026-11-20 iPhone 11 一張畫面的地板：DA3 ×1.43–1.59、student_real ×1.40–1.54），
所以每張用地板校正：鏡頭離地高度與俯仰已知（car.json），畫面下方中間的地板像素可以算出真正的深度，
取「幾何深度 / 模型深度」的中位數當這張的比例，再做指數平滑。下方被障礙物擋住時（比例離平滑值太遠）沿用平滑值。
障礙：校正後的點換到車身水平座標，離地 obst_min_z–obst_max_z、前方 max_range 內，依左右位置分成 左 / 中 / 右 三區，
每區取前方距離的第 10 百分位（少數雜點不會觸發）。中區寬度 = 車寬一半 + 餘裕。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Geometry:
    fx: float
    fy: float
    cx: float
    cy: float
    cam_height: float     # 鏡頭離地（m）
    pitch_up: float       # 鏡頭往上仰（rad；car.yaml rpy 的 pitch 取負號）
    half_width: float = 0.13   # 中區：車寬一半 0.08 + 0.05 餘裕

    @classmethod
    def from_manifest(cls, m: dict) -> "Geometry":
        c = m["camera"]
        return cls(c["fx"], c["fy"], c["cx"], c["cy"], m["camera_xyz_in_base"][2] + m["base_height"],
                   math.radians(-c["rpy_in_base_deg"][1]))

    def floor_depth(self, v: np.ndarray) -> np.ndarray:
        """第 v 列的地板在相機座標的深度 z（地平線以上為 inf）。"""
        down = (v - self.cy) / self.fy * math.cos(self.pitch_up) - math.sin(self.pitch_up)
        with np.errstate(divide="ignore"):
            return np.where(down > 1e-3, self.cam_height / np.maximum(down, 1e-9), np.inf)


def floor_scale(depth: np.ndarray, g: Geometry, rows=(0.80, 0.97), cols=(0.33, 0.67)) -> float | None:
    """畫面下方中間（預設 80–97% 高、中間 1/3 寬）當地板，回傳 幾何深度 / 模型深度 的中位數。"""
    h, w = depth.shape
    r0, r1, c0, c1 = int(rows[0] * h), int(rows[1] * h), int(cols[0] * w), int(cols[1] * w)
    sub = depth[r0:r1, c0:c1]
    geo = g.floor_depth(np.arange(r0, r1, dtype=np.float64) * (480.0 / h if abs(g.cy * 2 - h) > 40 else 1.0))[:, None]
    ok = (sub > 0.05) & np.isfinite(geo)
    if ok.sum() < 50:
        return None
    return float(np.median((geo / np.where(sub > 0, sub, np.nan))[ok]))


@dataclass
class Clearance:
    left: float
    center: float
    right: float
    scale: float

    def as_dict(self) -> dict:
        return {k: round(v, 3) for k, v in self.__dict__.items()}


def clearance(depth: np.ndarray, g: Geometry, scale: float, stride: int = 4, max_range: float = 2.0,
              obst_min_z: float = 0.04, obst_max_z: float = 0.40, side_width: float = 0.45) -> Clearance:
    """校正後的深度 → 左 / 中 / 右 三區最近障礙的前方距離（沒有障礙時為 max_range）。"""
    h, w = depth.shape
    k = 640.0 / w if abs(g.cx * 2 - w) > 40 else 1.0    # 深度圖縮過時把像素座標換回內參的解析度
    vv, uu = np.mgrid[0:h:stride, 0:w:stride]
    z = depth[::stride, ::stride] * scale
    ok = (z > 0.05) & np.isfinite(z)
    x = (uu * k - g.cx) / g.fx * z
    y = (vv * k - g.cy) / g.fy * z
    c, s = math.cos(g.pitch_up), math.sin(g.pitch_up)
    height = g.cam_height - y * c + z * s
    fwd = z * c + y * s
    obst = ok & (height > obst_min_z) & (height < obst_max_z) & (fwd > 0.05) & (fwd < max_range)

    def near(mask):
        sel = fwd[obst & mask]
        return float(np.percentile(sel, 10)) if sel.size >= 8 else max_range
    return Clearance(left=near((x < -g.half_width) & (x > -side_width)), center=near(np.abs(x) <= g.half_width),
                     right=near((x > g.half_width) & (x < side_width)), scale=scale)


class ScaleFilter:
    """地板比例的指數平滑；單張比例離平滑值超過 max_jump（倍）時不採用（下方可能是障礙物）。"""

    def __init__(self, init: float = 0.68, alpha: float = 0.1, max_jump: float = 1.4, lo: float = 0.4, hi: float = 1.2):
        self.value, self.alpha, self.max_jump, self.lo, self.hi = init, alpha, max_jump, lo, hi

    def update(self, s: float | None) -> float:
        if s is not None and self.lo <= s <= self.hi and 1 / self.max_jump <= s / self.value <= self.max_jump:
            self.value = (1 - self.alpha) * self.value + self.alpha * s
        return self.value


def reactive_command(cl: Clearance, stop_m: float = 0.35, slow_m: float = 0.8, v: float = 0.2, w_turn: float = 0.5,
                     prefer: float = 0.0) -> tuple[float, float, str]:
    """只看深度的避障：中間空就往前（偏向較空的一側），變近就邊走邊轉，太近就停下轉向較空的一側。"""
    side = 1.0 if cl.left > cl.right + 0.05 else -1.0 if cl.right > cl.left + 0.05 else (1.0 if prefer >= 0 else -1.0)
    if cl.center < stop_m:
        return 0.0, side * w_turn, "太近：原地轉向較空的一側"
    if cl.center < slow_m:
        return 0.6 * v, side * 0.8 * w_turn, "變近：邊走邊轉"
    bias = 0.0 if abs(cl.left - cl.right) < 0.2 else side * 0.2
    return v, bias, "前方空：往前"


def safe_command(v: float, w: float, cl: Clearance, stop_m: float = 0.35) -> tuple[float, float, bool]:
    """模型輸出的指令經過安全層：前方太近就不准往前（只留轉向；沒有轉向時轉向較空的一側）。回傳 (v, w, 是否被改)。"""
    if cl.center < stop_m and v > 0:
        side = 1.0 if cl.left >= cl.right else -1.0
        return 0.0, w if abs(w) > 0.05 else side * 0.5, True
    return v, w, False
