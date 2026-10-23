"""由場景清單畫出真值 occupancy grid：牆與障礙物為 occupied，房間內其餘為 free，房間外為 unknown。"""

from __future__ import annotations

import numpy as np

from mapping.occupancy import FREE, OCCUPIED, UNKNOWN, GridSpec

WALL_THICKNESS_M = 0.2


def gt_grid(manifest: dict, spec: GridSpec) -> np.ndarray:
    x, y = spec.cell_centers()
    half = manifest["room_half_m"]
    inner = half - WALL_THICKNESS_M / 2
    outer = half + WALL_THICKNESS_M / 2
    grid = np.full(x.shape, UNKNOWN, dtype=np.int8)
    inside = (np.abs(x) < inner) & (np.abs(y) < inner)
    grid[inside] = FREE
    wall = (np.abs(x) <= outer) & (np.abs(y) <= outer) & ~inside
    grid[wall] = OCCUPIED
    for o in manifest["obstacles"]:
        box = (np.abs(x - o["x"]) <= o["sx"] / 2) & (np.abs(y - o["y"]) <= o["sy"] / 2)
        grid[box] = OCCUPIED
    return grid
