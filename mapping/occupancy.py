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
        free_cells, hit_cells = [], []
        for k in range(len(end_cells)):
            line = _bresenham(start_cell, end_cells[k])
            # 沿射線線性內插高度，只保留高度在車身範圍內的格子
            heights = origin[2] + (end_z[k] - origin[2]) * np.linspace(0.0, 1.0, len(line))
            low = heights <= p.clear_max_z
            if is_floor[k] and not far[k]:
                free_cells.append(line[low])               # 看到地板：可通行
            else:
                free_cells.append(line[:-1][low[:-1]])     # 終點那格不標 free（可能是牆的底部）
                if is_obstacle[k] and not far[k]:
                    hit_cells.append(line[-1:])
        free = self._valid_unique(np.concatenate(free_cells) if free_cells else np.empty((0, 2), np.int64))
        hits = self._valid_unique(np.concatenate(hit_cells) if hit_cells else np.empty((0, 2), np.int64))
        if len(hits) and len(free):
            # 同一幀內，命中優先於經過：否則牆的格子會被旁邊射線的 free 抵消
            width = self.spec.size_xy[0]
            free = free[~np.isin(free[:, 0] * width + free[:, 1], hits[:, 0] * width + hits[:, 1])]
        self._update(free, p.miss_logodds)
        self._update(hits, p.hit_logodds)
        self.frames += 1

    def _valid_unique(self, cells: np.ndarray) -> np.ndarray:
        # 同一幀內重複經過的格子只更新一次
        return np.unique(cells[self.spec.in_bounds(cells)], axis=0) if len(cells) else cells

    def _update(self, cells: np.ndarray, delta: float) -> None:
        if len(cells) == 0:
            return
        lo, hi = self.params.clamp
        self.logodds[cells[:, 0], cells[:, 1]] = np.clip(self.logodds[cells[:, 0], cells[:, 1]] + delta, lo, hi)

    def mark_free_disk(self, xy: tuple[float, float], radius: float) -> None:
        """把車體所在的圓盤標為 free（車子站的地方一定可通行）。"""
        x, y = self.spec.cell_centers()
        mask = (x - xy[0]) ** 2 + (y - xy[1]) ** 2 <= radius ** 2
        self.logodds[mask] = np.minimum(self.logodds[mask], self.params.free_threshold - 0.1)

    def grid(self) -> np.ndarray:
        out = np.full(self.logodds.shape, UNKNOWN, dtype=np.int8)
        out[self.logodds <= self.params.free_threshold] = FREE
        out[self.logodds >= self.params.occupied_threshold] = OCCUPIED
        return out


def _bresenham(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """格子 a 到 b（含兩端）的整數直線。"""
    (i0, j0), (i1, j1) = (int(a[0]), int(a[1])), (int(b[0]), int(b[1]))
    di, dj = abs(i1 - i0), abs(j1 - j0)
    n = max(di, dj) + 1
    return np.stack([np.round(np.linspace(i0, i1, n)), np.round(np.linspace(j0, j1, n))], axis=1).astype(np.int64)
