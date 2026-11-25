"""單目深度 → 前方障礙距離（更新紀錄 072）：自動駕駛的安全層，也可以單獨當「往空的地方走」的避障駕駛。

尺度：深度模型在實車畫面上的公尺尺度偏大（2026-11-20 iPhone 11 一張畫面的地板：DA3 ×1.43–1.59、student_real ×1.40–1.54），
所以每張用地板校正：鏡頭離地高度與俯仰已知（car.json），畫面下方中間的地板像素可以算出真正的深度，
取「幾何深度 / 模型深度」的中位數當這張的比例，再做指數平滑。下方被障礙物擋住時（比例離平滑值太遠）沿用平滑值。
障礙：校正後的點換到車身水平座標，離地 obst_min_z–obst_max_z、前方 max_range 內，依左右位置分成 左 / 中 / 右 三區，
每區取前方距離的第 10 百分位（少數雜點不會觸發）。中區寬度 = 車寬一半 + 餘裕。

073 改用逆深度兩參數校正（floor_fit）：單一比例只在畫面最下方對得上，往遠處模型把距離壓縮（2026-11-20 space_s2b：
幾何 0.80 m 的地板校正後 0.61 m、1.36 m 的 0.81 m），算出的高度 2–5 cm，整條 0.8 m 左右的地板被當成障礙
（9 段錄影 100% 的畫面中間都小於 2 m）。地板各列的「模型逆深度 → 幾何逆深度」接近一條直線，擬合 1/真實 = a/模型 + b
之後同一段錄影 7 張畫面的地板（幾何 0.31–1.36 m 的列）高度在 −1.4 – +0.2 cm。floor_scale / ScaleFilter 保留給舊的程式與比較。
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
    half_width: float = 0.13   # 中區：車寬一半 0.08 + 0.05 餘裕（以車身中線為準）
    lat_offset: float = 0.0    # 鏡頭在車身中線左邊幾公尺（car.yaml camera.xyz_in_base 的 y）。074 之前沒算：
                               # 鏡頭偏左 6.5 cm，中區以鏡頭為中心時車身右緣 1.5 cm 不在中區內，實車撞到的椅腳都在右邊

    @classmethod
    def from_manifest(cls, m: dict) -> "Geometry":
        c = m["camera"]
        return cls(c["fx"], c["fy"], c["cx"], c["cy"], m["camera_xyz_in_base"][2] + m["base_height"],
                   math.radians(-c["rpy_in_base_deg"][1]), lat_offset=m["camera_xyz_in_base"][1])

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


def floor_fit(depth: np.ndarray, g: Geometry, max_floor_m: float = 1.5, near_m: float = 0.45, cols=(0.25, 0.75),
              bottom: float = 0.97, tol: float = 0.12, min_rows: int = 20) -> tuple[float, float] | None:
    """地板各列（幾何深度 < max_floor_m；更遠的列對俯仰角太敏感）取中間 cols 寬的模型逆深度中位數，擬合
    1/幾何深度 = a·(1/模型深度) + b。先用最近的地板（幾何 < near_m，很少被擋住）擬合，再逐步納入相對誤差 < tol 的列，
    被障礙物擋住的列（逆深度比地板大）會被排除。內點少於 min_rows 列或 a ≤ 0 時回傳 None。"""
    h, w = depth.shape
    k = 480.0 / h if abs(g.cy * 2 - h) > 40 else 1.0
    idx = np.arange(h)
    geo = g.floor_depth(idx * k)
    rows = idx[np.isfinite(geo) & (geo < max_floor_m) & (idx < bottom * h)]
    if rows.size < min_rows:
        return None
    sub = depth[rows][:, int(cols[0] * w):int(cols[1] * w)]
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = np.where(sub > 0.05, 1.0 / np.maximum(sub, 1e-6), np.nan)
        x = np.nanmedian(inv, axis=1) if np.isfinite(inv).any() else np.full(rows.size, np.nan)
    ok = np.isfinite(x)
    x, gd = x[ok], geo[rows][ok]
    y = 1.0 / gd
    mask = gd < near_m
    if mask.sum() < 5:
        return None
    for _ in range(4):
        a, b = np.polyfit(x[mask], y[mask], 1)
        mask = np.abs(a * x + b - y) / y < tol
        if mask.sum() < min_rows:
            return None
    return (float(a), float(b)) if a > 0 else None


def apply_floor_fit(depth: np.ndarray, a: float, b: float) -> np.ndarray:
    """模型深度 → 校正後的公尺深度；校正後的逆深度 ≤ 0.001（超過 1 km，或模型給 0）設為 0（無效，不算障礙）。"""
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = np.where(depth > 0.05, a / np.maximum(depth, 1e-6) + b, 0.0)
        return np.where(inv > 1e-3, 1.0 / np.maximum(inv, 1e-3), 0.0).astype(np.float32)


class FloorFitFilter:
    """逐張 floor_fit 的 (a, b) 做指數平滑。第一次擬合直接採用；之後新的擬合在兩個參考點（模型深度 1 m、0.4 m）
    算出的逆深度和平滑值差超過 max_rel 就不採用（地板大半被擋住、車子顛簸）；連續 reset_after 張不採用時改採新的（相機換了位置）。
    init 是 2026-11-20 space_s2b 幾張畫面的擬合值附近（a 1.6–2.0、b −0.66 – −1.07）。"""

    REF_INV = (1.0, 2.5)

    def __init__(self, init=(1.8, -0.8), alpha: float = 0.3, max_rel: float = 0.25, reset_after: int = 15):
        self.a, self.b = init
        self.alpha, self.max_rel, self.reset_after = alpha, max_rel, reset_after
        self.fitted = False
        self.rejects = 0

    def update(self, fit: tuple[float, float] | None) -> tuple[float, float]:
        if fit is None:
            return self.a, self.b
        a, b = fit
        if not self.fitted or self.rejects >= self.reset_after:
            self.a, self.b, self.fitted, self.rejects = a, b, True, 0
            return self.a, self.b
        cur = [self.a * r + self.b for r in self.REF_INV]
        new = [a * r + b for r in self.REF_INV]
        if all(abs(n - c) <= self.max_rel * abs(c) for n, c in zip(new, cur)):
            self.a = (1 - self.alpha) * self.a + self.alpha * a
            self.b = (1 - self.alpha) * self.b + self.alpha * b
            self.rejects = 0
        else:
            self.rejects += 1
        return self.a, self.b


@dataclass
class Clearance:
    left: float
    center: float
    right: float
    scale: float

    def as_dict(self) -> dict:
        return {k: round(v, 3) for k, v in self.__dict__.items()}


def clearance(depth: np.ndarray, g: Geometry, scale: float, stride: int = 4, max_range: float = 2.0,
              obst_min_z: float = 0.025, obst_max_z: float = 0.40, side_width: float = 0.45) -> Clearance:
    """校正後的深度 → 左 / 中 / 右 三區最近障礙的前方距離（沒有障礙時為 max_range）。
    左右以車身中線為準（鏡頭偏左 lat_offset）。離地下限 074 從 4 cm 降到 2.5 cm（實車撞到椅子底座；073 地板校正後地板高度在 ±1.5 cm 內）。"""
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
    y = g.lat_offset - x      # 車身座標的左右（左正）：影像的 x 往右、鏡頭在中線左邊 lat_offset
    return Clearance(left=near((y > g.half_width) & (y < side_width)), center=near(np.abs(y) <= g.half_width),
                     right=near((y < -g.half_width) & (y > -side_width)), scale=scale)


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


def safe_command(v: float, w: float, cl: Clearance, stop_m: float = 0.35, w_turn: float = 0.5,
                 side: float | None = None) -> tuple[float, float, bool]:
    """模型輸出的指令經過安全層：前方太近就不准往前（只留轉向；沒有轉向時轉向較空的一側，side 給定時用它）。
    回傳 (v, w, 是否被改)。"""
    if cl.center < stop_m and v > 0:
        if side is None:
            side = 1.0 if cl.left >= cl.right else -1.0
        return 0.0, w if abs(w) > 0.05 else side * w_turn, True
    return v, w, False
