"""深度 → 2D 障礙點，和建圖圈鎖住的地圖比對，求位姿修正（更新紀錄 046）。

重新定位只靠 ORB 關鍵幀；深度看到的牆和障礙物只拿來建圖與避障。ORB 一段時間沒有修正時，VIO 漂了，
深度看到的障礙物和地圖錯開也不會修正。這裡把一張深度裡的障礙點（地圖座標，用當下估計的位姿）在小範圍內平移、旋轉，
找和建圖圈的 occupied 格最吻合的位置。

參考地圖只用建圖圈鎖住的 occupied 格：導航中補畫的格子是用可能已經漂掉的位姿畫的，和它比對會「自己跟自己一致」。

只用落在地圖「看過」的格子（free 或 occupied）上的點：建圖圈只繞外圈，房間內部的障礙物常只有一面在地圖上。
demo046_gap_s33 在內部時大部分深度點打在地圖 unknown 的面上，比對把它們滑到 0.27 m 外另一個有畫的面，
4 次發布的修正都讓誤差變大（0.06 → 0.20 m）。去掉這些點後只剩一個面時是退化情況，尖度檢查會擋掉。

分數：每個點到最近 occupied 格的距離 d，exp(−d² / 2σ²) 的平均。建圖圈沒看過的障礙物上的點對每個候選都約為 0，
只降低分數、不偏向某個方向。

退化與歧義（例如只看到一面牆，沿牆方向怎麼移都一樣）：最佳解往 8 個方向各移 probe_m、往兩邊各轉 probe_deg，
分數都要掉 min_drop 的比例以上才接受。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt

from mapping.occupancy import GridSpec


@dataclass
class ScanMatchParams:
    stride: int = 8              # 深度取樣間隔（像素）
    max_range: float = 4.0          # 和建圖相同
    min_z: float = 0.08          # 和建圖的障礙物高度範圍相同
    max_z: float = 1.8
    voxel: float = 0.05          # 2D 去重複
    sigma: float = 0.05
    max_shift: float = 0.4
    max_deg: float = 8.0
    deg_step: float = 2.0
    probe_m: float = 0.1
    probe_deg: float = 3.0


@dataclass
class MatchResult:
    dx: float
    dy: float
    dyaw: float          # rad，繞 center 旋轉
    score: float
    score_zero: float    # 不修正時的分數
    inliers: int         # 最佳解下距離 < 2σ 的點數
    points: int
    min_drop: float      # 最佳解往各方向偏一點時，分數掉的最小比例
    perp_drop: float = 0.0   # 垂直於最平坦方向的分數下降（只看到一面牆時，垂直牆的方向仍可觀）
    axis: float = 0.0        # 最平坦（不可觀）的平移方向（rad）
    rot_drop: float = 0.0    # 轉 ±probe_deg 時的分數下降

    @property
    def shift(self) -> float:
        return math.hypot(self.dx, self.dy)

    @property
    def ratio(self) -> float:
        """最佳解下對得上的點的比例。"""
        return self.inliers / self.points if self.points else 0.0


def scan_points(depth: np.ndarray, intrinsics, t_map_cam: np.ndarray, p: ScanMatchParams) -> np.ndarray:
    """深度影像 → 障礙點的地圖 xy (N, 2)，以 voxel 去重複。"""
    fx, fy, cx, cy = intrinsics
    s = p.stride
    v, u = np.mgrid[s // 2:depth.shape[0]:s, s // 2:depth.shape[1]:s]
    z = depth[v, u].astype(np.float64)
    ok = np.isfinite(z) & (z > 0.1) & (z < p.max_range)
    pc = np.stack([(u[ok] - cx) / fx * z[ok], (v[ok] - cy) / fy * z[ok], z[ok]], axis=1)
    pts = pc @ t_map_cam[:3, :3].T + t_map_cam[:3, 3]
    pts = pts[(pts[:, 2] >= p.min_z) & (pts[:, 2] <= p.max_z), :2]
    if len(pts) == 0:
        return pts
    _, keep = np.unique(np.floor(pts / p.voxel).astype(np.int64), axis=0, return_index=True)
    return pts[keep]


class LikelihoodField:
    """occupied 格 → 每格的 exp(−d² / 2σ²)，d 是到最近 occupied 格的距離。"""

    def __init__(self, occupied: np.ndarray, spec: GridSpec, sigma: float, known: np.ndarray | None = None):
        self.spec = spec
        self.sigma = sigma
        self.known = known   # 地圖看過的格子（free 或 occupied）；None 表示全部都用
        d = distance_transform_edt(~occupied) * spec.resolution
        self.dist = d
        self.field = np.exp(-d * d / (2 * sigma * sigma)).astype(np.float32)

    def observed(self, pts: np.ndarray) -> np.ndarray:
        """只留落在看過的格子上的點。"""
        if self.known is None or len(pts) == 0:
            return pts
        res = self.spec.resolution
        j = np.floor((pts[:, 0] - self.spec.origin_xy[0]) / res).astype(np.int64)
        i = np.floor((pts[:, 1] - self.spec.origin_xy[1]) / res).astype(np.int64)
        h, w = self.known.shape
        ok = (i >= 0) & (i < h) & (j >= 0) & (j < w)
        ok[ok] = self.known[i[ok], j[ok]]
        return pts[ok]

    def lookup(self, xy: np.ndarray) -> np.ndarray:
        """xy (..., 2) → 分數；地圖外為 0。"""
        res = self.spec.resolution
        j = np.floor((xy[..., 0] - self.spec.origin_xy[0]) / res).astype(np.int64)
        i = np.floor((xy[..., 1] - self.spec.origin_xy[1]) / res).astype(np.int64)
        h, w = self.field.shape
        ok = (i >= 0) & (i < h) & (j >= 0) & (j < w)
        out = np.zeros(xy.shape[:-1], np.float32)
        out[ok] = self.field[i[ok], j[ok]]
        return out


def _rot(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def transform(pts: np.ndarray, center, dx: float, dy: float, dyaw: float) -> np.ndarray:
    """p → c + R(dyaw)(p − c) + (dx, dy)。"""
    c = np.asarray(center, np.float64)
    return (pts - c) @ _rot(dyaw).T + c + np.array([dx, dy])


def _search(field: LikelihoodField, pts, center, shifts: np.ndarray, yaws: np.ndarray):
    """所有 (yaw, shift) 組合的平均分數，回傳最佳的 (score, dx, dy, dyaw)。"""
    best = (-1.0, 0.0, 0.0, 0.0)
    for a in yaws:
        q = transform(pts, center, 0.0, 0.0, a)
        scores = field.lookup(q[None, :, :] + shifts[:, None, :]).mean(axis=1)
        k = int(np.argmax(scores))
        if scores[k] > best[0]:
            best = (float(scores[k]), float(shifts[k, 0]), float(shifts[k, 1]), float(a))
    return best


def _search_cells(field: LikelihoodField, pts, center, half_cells: int, yaws: np.ndarray):
    """粗搜尋：平移是整數格，每個角度只算一次格子索引，平移只加整數位移（比 _search 快約 3 倍）。"""
    res, (h, w) = field.spec.resolution, field.field.shape
    k = np.arange(-half_cells, half_cells + 1)
    di, dj = (a.reshape(-1) for a in np.meshgrid(k, k, indexing="ij"))
    padded = np.pad(field.field, half_cells)   # 移出地圖的點分數為 0
    best = (-1.0, 0.0, 0.0, 0.0)
    for a in yaws:
        q = transform(pts, center, 0.0, 0.0, a)
        j = np.floor((q[:, 0] - field.spec.origin_xy[0]) / res).astype(np.int64)
        i = np.floor((q[:, 1] - field.spec.origin_xy[1]) / res).astype(np.int64)
        ok = (i >= 0) & (i < h) & (j >= 0) & (j < w)
        i, j = i[ok] + half_cells, j[ok] + half_cells
        scores = padded[i[None, :] + di[:, None], j[None, :] + dj[:, None]].sum(axis=1) / len(pts)
        n = int(np.argmax(scores))
        if scores[n] > best[0]:
            best = (float(scores[n]), dj[n] * res, di[n] * res, float(a))
    return best


def _grid(half: float, step: float) -> np.ndarray:
    v = np.arange(-half, half + step / 2, step)
    return np.stack(np.meshgrid(v, v), axis=-1).reshape(-1, 2)


def match(field: LikelihoodField, pts: np.ndarray, center, p: ScanMatchParams) -> MatchResult | None:
    """粗搜尋（一格、deg_step）後在最佳解附近細搜尋（1 cm、0.5°）。只用落在看過的格子上的點（見檔頭）。"""
    pts = field.observed(pts)
    if len(pts) == 0:
        return None
    score = lambda dx, dy, a: float(field.lookup(transform(pts, center, dx, dy, a)).mean())
    yaws = np.radians(np.arange(-p.max_deg, p.max_deg + p.deg_step / 2, p.deg_step))
    _, dx, dy, a = _search_cells(field, pts, center, round(p.max_shift / field.spec.resolution), yaws)
    fine_yaws = a + np.radians(np.arange(-p.deg_step / 2, p.deg_step / 2 + 0.25, 0.5))
    s, fx, fy, a = _search(field, pts, center, _grid(field.spec.resolution, 0.01) + (dx, dy), fine_yaws)
    probes = [score(fx + p.probe_m * math.cos(t), fy + p.probe_m * math.sin(t), a)
              for t in np.arange(8) * math.pi / 4]
    probes += [score(fx, fy, a + math.radians(sign * p.probe_deg)) for sign in (-1, 1)]
    min_drop = (s - max(probes)) / s if s > 0 else 0.0
    drops = [(s - v) / s if s > 0 else 0.0 for v in probes]
    along = [min(drops[k], drops[k + 4]) for k in range(4)]    # 0°、45°、90°、135° 這 4 個軸，兩個方向都要掉
    k0 = int(np.argmin(along))
    perp_drop, axis, rot_drop = along[(k0 + 2) % 4], k0 * math.pi / 4, min(drops[8:])
    d = field.dist
    q = transform(pts, center, fx, fy, a)
    res = field.spec.resolution
    j = np.clip(np.floor((q[:, 0] - field.spec.origin_xy[0]) / res).astype(np.int64), 0, d.shape[1] - 1)
    i = np.clip(np.floor((q[:, 1] - field.spec.origin_xy[1]) / res).astype(np.int64), 0, d.shape[0] - 1)
    inliers = int((d[i, j] < 2 * p.sigma).sum())
    return MatchResult(fx, fy, a, s, score(0.0, 0.0, 0.0), inliers, len(pts), min_drop, perp_drop, axis, rot_drop)


def observable_correction(r: MatchResult, min_drop: float):
    """只取可觀的分量（更新紀錄 050）：各方向都夠尖 → 整個修正；只有一個軸平坦（只看到一面牆）→ 平移只留垂直那個軸的分量，
    旋轉夠尖才留；兩個軸都平坦 → None。b50_s3 的 225 次比對有 96 次因為退化整個不用，其中有估計位姿差 0.25 m、
    垂直牆的方向明明對得上的。"""
    if r.min_drop >= min_drop:
        return r.dx, r.dy, r.dyaw
    if r.perp_drop < min_drop:
        return None
    nx, ny = -math.sin(r.axis), math.cos(r.axis)
    k = r.dx * nx + r.dy * ny
    return k * nx, k * ny, (r.dyaw if r.rot_drop >= min_drop else 0.0)


def correction_matrix(r: MatchResult, center) -> np.ndarray:
    """左乘到 map 座標的 4×4 修正（和 /reloc/correction 同一種表示）。"""
    m = np.eye(4)
    rot = _rot(r.dyaw)
    m[:2, :2] = rot
    c = np.asarray(center, np.float64)
    m[:2, 3] = c + np.array([r.dx, r.dy]) - rot @ c
    return m
