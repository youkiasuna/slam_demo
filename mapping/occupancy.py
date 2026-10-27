"""2D occupancy grid：把深度影像依相機位姿投影到地面平面，用 log-odds 累積。

座標：世界座標 z 朝上、地面 z = 0。格子 (i, j) 的中心在 origin + ((j + 0.5)·res, (i + 0.5)·res)，
i 是 y 方向（列）、j 是 x 方向（行），和 ROS nav_msgs/OccupancyGrid 相同。

每個取樣像素：
  - 高度在 [obstacle_min_z, obstacle_max_z] 的點 → 終點格標 occupied，射線經過的格標 free
  - 高度低於 floor_max_z 的點（看到地板）→ 射線與終點都標 free
  - 其他（太高或超過 max_range）→ 射線在地面上的投影標 free（截在 max_range，終點格不標），不標 occupied
射線只有在高度低於 clear_max_z 的那一段才標 free：從矮障礙物上方越過的射線（例如看向遠處牆面高處）
不能把障礙物清掉。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

UNKNOWN, FREE, OCCUPIED = -1, 0, 100


@dataclass
class GridSpec:
    resolution: float = 0.05
    origin_xy: tuple[float, float] = (-4.5, -4.5)
    size_xy: tuple[int, int] = (180, 180)  # (寬 = x 方向格數, 高 = y 方向格數)

    def world_to_cell(self, xy: np.ndarray) -> np.ndarray:
        """(N, 2) 世界座標 → (N, 2) 整數 (i, j)。"""
        ij = np.floor((xy - np.asarray(self.origin_xy)) / self.resolution).astype(np.int64)
        return ij[:, ::-1]

    def in_bounds(self, ij: np.ndarray) -> np.ndarray:
        return (ij[:, 0] >= 0) & (ij[:, 0] < self.size_xy[1]) & (ij[:, 1] >= 0) & (ij[:, 1] < self.size_xy[0])

    def cell_centers(self) -> tuple[np.ndarray, np.ndarray]:
        xs = self.origin_xy[0] + (np.arange(self.size_xy[0]) + 0.5) * self.resolution
        ys = self.origin_xy[1] + (np.arange(self.size_xy[1]) + 0.5) * self.resolution
        return np.meshgrid(xs, ys)


@dataclass
class MapperParams:
    pixel_stride: int = 8
    min_range: float = 0.15
    max_range: float = 4.0
    floor_max_z: float = 0.05
    obstacle_min_z: float = 0.08
    obstacle_max_z: float = 1.8
    clear_max_z: float = 0.3          # 射線高度低於此值才標 free（略高於車身 0.24 m）
    hit_logodds: float = 0.85
    miss_logodds: float = -0.4
    clamp: tuple[float, float] = (-4.0, 4.0)
    occupied_threshold: float = 0.6   # log-odds 高於此值 → occupied
    free_threshold: float = -0.6      # 低於此值 → free


@dataclass
class OccupancyMapper:
    spec: GridSpec = field(default_factory=GridSpec)
    params: MapperParams = field(default_factory=MapperParams)

    def __post_init__(self) -> None:
        self.logodds = np.zeros((self.spec.size_xy[1], self.spec.size_xy[0]), dtype=np.float32)
        self.frames = 0
        self.locked = None        # lock_known 之後：鎖住的格子（bool 遮罩）與它們的值
        self.locked_vals = None

    def _rays(self, depth: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
        """取樣像素 → 相機光學座標下的 3D 點 (N, 3)，只留有效深度。"""
        s = self.params.pixel_stride
        v, u = np.mgrid[s // 2:depth.shape[0]:s, s // 2:depth.shape[1]:s]
        z = depth[v, u].astype(np.float64)
        ok = np.isfinite(z) & (z > self.params.min_range)
        u, v, z = u[ok], v[ok], z[ok]
        return np.stack([(u - cx) / fx * z, (v - cy) / fy * z, z], axis=1)

    def integrate(self, depth: np.ndarray, intrinsics: tuple[float, float, float, float], t_world_camera: np.ndarray) -> None:
        p = self.params
        pts_cam = self._rays(depth, *intrinsics)
        if len(pts_cam) == 0:
            return
        r = t_world_camera[:3, :3]
        origin = t_world_camera[:3, 3]
        pts = pts_cam @ r.T + origin
        ranges = np.linalg.norm(pts_cam, axis=1)

        is_obstacle = (pts[:, 2] >= p.obstacle_min_z) & (pts[:, 2] <= p.obstacle_max_z) & (ranges <= p.max_range)
        is_floor = pts[:, 2] <= p.floor_max_z
        # 太遠或太高的點：只把方向投影到地面、截在 max_range，當成 free 射線
        far = ~(is_obstacle | is_floor) | (ranges > p.max_range)
        direction = pts[:, :2] - origin[:2]
        dist2d = np.linalg.norm(direction, axis=1)
        limit = np.where(far, np.minimum(dist2d, p.max_range), dist2d)
        scale = np.divide(limit, dist2d, out=np.ones_like(limit), where=dist2d > 1e-9)
        ends = origin[:2] + direction * scale[:, None]
        end_z = origin[2] + (pts[:, 2] - origin[2]) * scale   # 截斷後終點的高度

        start_cell = self.spec.world_to_cell(origin[None, :2])[0]
        end_cells = self.spec.world_to_cell(ends)
        # 一次展開所有射線經過的格子（每條 max(|Δi|, |Δj|) + 1 格），取代逐條射線的 Python 迴圈
        delta = end_cells - start_cell
        n = np.abs(delta).max(axis=1) + 1
        ray = np.repeat(np.arange(len(n)), n)
        step = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        t = np.where(n[ray] > 1, step / np.maximum(n[ray] - 1, 1), 0.0)
        cells = np.round(start_cell + delta[ray] * t[:, None]).astype(np.int64)
        # 沿射線線性內插高度，只保留高度在車身範圍內的格子
        low = origin[2] + (end_z[ray] - origin[2]) * t <= p.clear_max_z
        last = step == n[ray] - 1
        floor_ray = (is_floor & ~far)[ray]
        # 看到地板：整條（含終點）可通行；其他：終點那格不標 free（可能是牆的底部）
        free_cells = cells[low & (floor_ray | ~last)]
        hit_cells = cells[last & (is_obstacle & ~far)[ray]]
        free = self._valid_linear(free_cells)
        hits = self._valid_linear(hit_cells)
        # 同一幀內，命中優先於經過：否則牆的格子會被旁邊射線的 free 抵消
        free = np.setdiff1d(free, hits, assume_unique=True)
        self._update(free, p.miss_logodds)
        self._update(hits, p.hit_logodds)
        self.restore_locked()
        self.frames += 1

    def _valid_linear(self, cells: np.ndarray) -> np.ndarray:
        """界內的格子轉成一維索引並去重複（同一幀內重複經過的格子只更新一次）。"""
        cells = cells[self.spec.in_bounds(cells)]
        return np.unique(cells[:, 0] * self.spec.size_xy[0] + cells[:, 1])

    def _update(self, linear: np.ndarray, delta: float) -> None:
        if len(linear) == 0:
            return
        lo, hi = self.params.clamp
        flat = self.logodds.reshape(-1)
        flat[linear] = np.clip(flat[linear] + delta, lo, hi)

    def mark_free_disk(self, xy: tuple[float, float], radius: float, override_locked: bool = False) -> None:
        """把車體所在的圓盤標為 free（車子站的地方一定可通行）。
        override_locked：連鎖住的格子也改（呼叫端確認位姿可信時）。b40_s33 位姿漂了 0.3–0.7 m 時把障礙物畫在車子真正站的地方，
        探索後被鎖住，之後定位修回 0.01 m，車子所在格仍是 occupied，規劃一直失敗（0/4，更新紀錄 046）。"""
        x, y = self.spec.cell_centers()
        mask = (x - xy[0]) ** 2 + (y - xy[1]) ** 2 <= radius ** 2
        self.logodds[mask] = np.minimum(self.logodds[mask], self.params.free_threshold - 0.1)
        if override_locked and self.locked is not None:
            self.locked_vals[mask[self.locked]] = self.logodds[mask & self.locked]
        self.restore_locked()

    def lock_known(self) -> int:
        """鎖住目前已判定 free / occupied 的格子，之後的整合只改其他（unknown 或還沒確定的）格子。回傳鎖住的格數。"""
        p = self.params
        self.locked = (self.logodds <= p.free_threshold) | (self.logodds >= p.occupied_threshold)
        self.locked_vals = self.logodds[self.locked].copy()
        return int(self.locked.sum())

    def restore_locked(self) -> None:
        if self.locked is not None:
            self.logodds[self.locked] = self.locked_vals

    def grid(self) -> np.ndarray:
        out = np.full(self.logodds.shape, UNKNOWN, dtype=np.int8)
        out[self.logodds <= self.params.free_threshold] = FREE
        out[self.logodds >= self.params.occupied_threshold] = OCCUPIED
        return out
