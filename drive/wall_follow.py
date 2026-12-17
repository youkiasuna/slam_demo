"""沿左牆走（更新紀錄 164）：像走迷宮一樣把障礙物保持在左邊固定距離。

鏡頭看不到正側面，左邊多遠用目前建到一半的 /map 和 map → base_link 算（先前在前方看過的牆已經在地圖上）；
前方和左前方再用當下的深度距離把關。只用自己的估計，不用真值。所有距離、增益都是起始值，沒有量測依據。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

OCCUPIED = 100


def map_distances(grid: np.ndarray, origin_xy, res: float, xy, yaw: float,
                  side_m: float = 1.2) -> tuple[float | None, float | None]:
    """回傳 (左邊最近障礙離車身中線幾公尺, 正前方最近障礙幾公尺)；沒有就是 None。
    左邊看 x' ∈ [-0.1, 0.5]、y' ∈ (0, side_m]；前方看 |y'| ≤ 0.13、x' ∈ (0, 1.0]（x' 前、y' 左）。"""
    h, w = grid.shape
    r = int(math.ceil((side_m + 0.6) / res))
    ci, cj = int((xy[1] - origin_xy[1]) / res), int((xy[0] - origin_xy[0]) / res)
    i0, j0 = max(ci - r, 0), max(cj - r, 0)
    ii, jj = np.nonzero(grid[i0:min(ci + r + 1, h), j0:min(cj + r + 1, w)] == OCCUPIED)
    if len(ii) == 0:
        return None, None
    dx = origin_xy[0] + (jj + j0 + 0.5) * res - xy[0]
    dy = origin_xy[1] + (ii + i0 + 0.5) * res - xy[1]
    x = math.cos(yaw) * dx + math.sin(yaw) * dy
    y = -math.sin(yaw) * dx + math.cos(yaw) * dy
    left = y[(x >= -0.1) & (x <= 0.5) & (y > 0) & (y <= side_m)]
    front = x[(x > 0) & (x <= 1.0) & (np.abs(y) <= 0.13)]
    return (float(left.min()) if len(left) else None), (float(front.min()) if len(front) else None)


@dataclass
class WallConfig:
    target_m: float = 0.35      # 車身中線離左邊障礙
    front_m: float = 0.5        # 深度看到前方比這近：原地右轉
    map_front_m: float = 0.35   # 地圖上正前方比這近：原地右轉
    release_m: float = 0.15     # 開始右轉後，前方要多空出這麼多才停
    lost_m: float = 0.75        # 左邊超過這麼遠：牆到盡頭了，往左繞
    left_near_m: float = 0.4    # 深度看到左前方比這近：不准往左
    v: float = 0.10
    turn_w: float = 0.5
    k: float = 1.5              # 距離誤差 → 角速度
    max_w: float = 0.35


class WallFollower:
    def __init__(self, cfg: WallConfig | None = None):
        self.cfg = cfg or WallConfig()
        self.reset()

    def reset(self) -> None:
        self.turning = False    # 正在原地右轉
        self.found = False      # 左邊碰過牆了（之前先直走去找）
        self.state = "找牆"

    def command(self, center: float, left_ahead: float, left_m: float | None, front_m: float | None) -> tuple[float, float]:
        """center / left_ahead：深度的前方中間、左前方距離；left_m / front_m：地圖算的。回傳 (v, w)，w 正 = 左。"""
        c = self.cfg
        extra = c.release_m if self.turning else 0.0
        if center < c.front_m + extra or (front_m is not None and front_m < c.map_front_m + extra):
            self.turning, self.found, self.state = True, True, "前方擋住，右轉"
            return 0.0, -c.turn_w
        self.turning = False
        if left_m is not None and left_m <= c.target_m + 0.25:
            self.found = True
        if not self.found:
            self.state = "找牆"
            return c.v, 0.0
        if left_m is None or left_m > c.lost_m:
            if left_ahead < c.left_near_m:
                self.state = "左前方有東西，直走"
                return c.v, 0.0
            self.state = "左邊沒牆，往左繞"
            return c.v * 0.8, c.max_w
        w = max(-c.max_w, min(c.max_w, c.k * (left_m - c.target_m)))
        if left_ahead < c.left_near_m:
            w = min(w, -0.25)
        self.state = "沿左牆"
        return c.v * (1.0 - 0.4 * abs(w) / c.max_w), w
