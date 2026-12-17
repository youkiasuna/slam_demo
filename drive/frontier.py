"""建圖時往未知區域開（更新紀錄 146）：在目前的佔據地圖上，找「看得到最多 unknown」的方向。

只決定「前方本來就空、會直走」時要往哪邊偏；避障（深度距離、模型轉向、不往前）完全不受影響。
用自己的 /map 和 TF，不用真值。
"""

from __future__ import annotations

import math

import numpy as np

UNKNOWN, OCCUPIED = -1, 100


def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def unknown_in_direction(grid: np.ndarray, origin_xy, res: float, xy, heading: float, half_width: float = math.radians(10),
                         start_m: float = 0.4, range_m: float = 2.5, unknown_cap_m: float = 2.0) -> int:
    """從 xy 往 heading ± half_width 打 5 條射線，數看得到的 unknown 取樣數（= 沒看過的長度 / 解析度；遇到 occupied 停，每條最多算 unknown_cap_m）。
    按長度、不按格子數：遠處的扇形格子多，按格子數時正前方深度看不到的遠處永遠贏過左右沒看過的近處（146 重播）。
    start_m 以內不算（鏡頭看不到腳邊，永遠是 unknown）。"""
    h, w = grid.shape
    steps = np.arange(1, int(range_m / res) + 1)
    a = heading + np.linspace(-half_width, half_width, 5)
    r = steps * res
    jj = np.floor((xy[0] + np.cos(a)[:, None] * r[None, :] - origin_xy[0]) / res).astype(np.int64)
    ii = np.floor((xy[1] + np.sin(a)[:, None] * r[None, :] - origin_xy[1]) / res).astype(np.int64)
    inside = (ii >= 0) & (ii < h) & (jj >= 0) & (jj < w)
    v = np.full(ii.shape, OCCUPIED, np.int16)
    v[inside] = grid[ii[inside], jj[inside]]
    blocked = np.cumsum(v == OCCUPIED, axis=1) > 0
    unk = (v == UNKNOWN) & ~blocked & (r[None, :] >= start_m)
    unk &= np.cumsum(unk, axis=1) <= int(unknown_cap_m / res)
    return int(unk.sum())


def best_direction(grid: np.ndarray, origin_xy, res: float, xy, yaw: float, previous: float | None = None,
                   min_samples: int = 40, keep: float = 0.8) -> float | None:
    """回傳要去的方向（地圖座標的角度），沒有值得去的回 None。離車頭越遠的方向打折（最多 30%）；
    上次選的方向還有最好分數的 keep 倍就沿用，避免左右跳。min_samples = 40 約是每條射線 0.4 m。"""
    score = lambda d: unknown_in_direction(grid, origin_xy, res, xy, d) * (1.0 - 0.3 * abs(wrap(d - yaw)) / math.pi)
    dirs = [wrap(yaw + math.radians(k)) for k in range(-180, 180, 15)]
    best = max(dirs, key=score)
    s = score(best)
    if s < min_samples:
        return None
    if previous is not None and score(previous) >= max(keep * s, min_samples):
        return previous
    return best
