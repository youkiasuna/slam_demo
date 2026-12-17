"""沿左牆 + 找未掃描區域（更新紀錄 166）：自動駕駛和自動補掃合併。

順序（前面成立就不看後面）：
  1. 前方擋住 → 原地右轉（WallFollower）
  2. 左邊還沒看過，或左邊是沒走過的空地 → 原地左轉 90°
  3. 沿左牆（WallFollower）
  4. 繞回來了，或走了一段地圖沒有增加 → 在地圖上找最近的灰色區域邊界，沿自己規劃的路開過去
  5. 沒有可去的灰色區域 → 開回出發點，停
只用自己的 /map 和 map → base_link。建圖圈中沒有 Nav2，路徑在這裡用格子 BFS 算；防撞照舊靠深度。
所有距離、門檻都是起始值，沒有量測依據。
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt, label

from drive.wall_follow import OCCUPIED, LapDetector, WallConfig, WallFollower

UNKNOWN, FREE = -1, 0


@dataclass
class ExploreConfig:
    look_m: float = 0.9          # 左邊看多遠
    spin_clear_m: float = 0.35   # 地圖上最近障礙比這遠才原地左轉 / 轉一圈（167：0.24 時在窄處轉，VIO 失效）
    min_width_m: float = 0.70    # 兩側障礙合起來比這窄的地方不進去（167）
    cooldown_m: float = 0.6      # 左轉之後至少走這麼遠才會再左轉
    visited_m: float = 0.35      # 走過的路多近算「走過了」
    stale_m: float = 2.0         # 走這麼遠，看過的格子增加不到 stale_cells → 改去找灰色區域
    stale_cells: int = 40
    clear_m: float = 0.35        # 規劃路徑離障礙（= 通道至少 0.7 m）
    min_frontier: int = 8        # 灰色邊界至少幾格才值得去
    reach_m: float = 0.3
    target_s: float = 40.0       # 一個目標最多花幾秒
    front_m: float = 0.35        # 跟路徑時深度看到前方比這近就轉


def left_view(grid: np.ndarray, origin_xy, res: float, xy, yaw: float, range_m: float) -> str:
    """左側 ±30° 看出去：'unknown'（多半沒看過）、'open'（多半是空地）、'wall'。"""
    h, w = grid.shape
    unknown = open_ = 0
    angles = [yaw + math.radians(a) for a in range(60, 121, 10)]
    for a in angles:
        for d in np.arange(0.15, range_m + 1e-9, res):
            j = int((xy[0] + d * math.cos(a) - origin_xy[0]) / res)
            i = int((xy[1] + d * math.sin(a) - origin_xy[1]) / res)
            v = grid[i, j] if 0 <= i < h and 0 <= j < w else UNKNOWN
            if v == OCCUPIED:
                break
            if v == UNKNOWN:
                unknown += 1
                break
        else:
            open_ += 1
    half = len(angles) // 2 + 1
    return "unknown" if unknown >= half else "open" if open_ >= half else "wall"


def passage_width(grid: np.ndarray, origin_xy, res: float, xy, heading: float, near: float = 0.15,
                  far: float = 0.8, side: float = 0.6) -> float:
    """往 heading 方向 near–far 公尺這段，左右最近障礙合起來的寬度；有一側 side 內沒有障礙就回傳很大。"""
    h, w = grid.shape
    r = int((far + side) / res) + 1
    ci, cj = int((xy[1] - origin_xy[1]) / res), int((xy[0] - origin_xy[0]) / res)
    i0, j0 = max(ci - r, 0), max(cj - r, 0)
    ii, jj = np.nonzero(grid[i0:max(ci + r + 1, 0), j0:max(cj + r + 1, 0)] == OCCUPIED)
    dx = origin_xy[0] + (jj + j0 + 0.5) * res - xy[0]
    dy = origin_xy[1] + (ii + i0 + 0.5) * res - xy[1]
    x = math.cos(heading) * dx + math.sin(heading) * dy
    y = -math.sin(heading) * dx + math.cos(heading) * dy
    sel = (x >= near) & (x <= far) & (np.abs(y) <= side)
    left, right = y[sel & (y >= 0)], -y[sel & (y < 0)]
    if len(left) == 0 or len(right) == 0:
        return 9.0
    return float(left.min() + right.min())


def plan_path(grid: np.ndarray, origin_xy, res: float, xy, *, goal_xy=None, skip=(), clear_m: float = 0.35,
              min_frontier: int = 8, reach_m: float = 0.3):
    """goal_xy 給定：走到那裡附近；沒給：走到最近的灰色區域邊界。回傳 (路徑點 [(x, y), …], 目標 (x, y)) 或 None。"""
    known = np.argwhere(grid != UNKNOWN)
    if len(known) == 0:
        return None
    h, w = grid.shape
    start = (int((xy[1] - origin_xy[1]) / res), int((xy[0] - origin_xy[0]) / res))
    lo = np.maximum(np.minimum(known.min(0), start) - 2, 0)
    hi = np.minimum(np.maximum(known.max(0), start) + 3, (h, w))
    g = grid[lo[0]:hi[0], lo[1]:hi[1]]
    s = (start[0] - lo[0], start[1] - lo[1])
    if not (0 <= s[0] < g.shape[0] and 0 <= s[1] < g.shape[1]):
        return None
    d_occ = distance_transform_edt(g != OCCUPIED) * res
    passable = (g == FREE) & (d_occ >= clear_m)
    ii, jj = np.ogrid[: g.shape[0], : g.shape[1]]
    passable |= (np.hypot(ii - s[0], jj - s[1]) * res <= 0.25) & (g != OCCUPIED)    # 起步時可能貼著障礙
    cx = origin_xy[0] + (np.arange(g.shape[1]) + lo[1] + 0.5) * res
    cy = origin_xy[1] + (np.arange(g.shape[0]) + lo[0] + 0.5) * res

    target = np.zeros(g.shape, bool)
    if goal_xy is not None:
        target = passable & (np.hypot(cx[None, :] - goal_xy[0], cy[:, None] - goal_xy[1]) <= reach_m)
    else:
        near_unknown = np.zeros(g.shape, bool)
        u = g == UNKNOWN
        near_unknown[1:] |= u[:-1]
        near_unknown[:-1] |= u[1:]
        near_unknown[:, 1:] |= u[:, :-1]
        near_unknown[:, :-1] |= u[:, 1:]
        lab, n = label((g == FREE) & near_unknown, structure=np.ones((3, 3)))
        sizes = np.bincount(lab.ravel(), minlength=n + 1)
        frontier = (sizes[lab] >= min_frontier) & (lab > 0)
        for x, y in skip:                       # 去過還是灰的（看不到的死角）不再去
            frontier &= np.hypot(cx[None, :] - x, cy[:, None] - y) > 0.4
        if not frontier.any():
            return None
        # 走到邊界前 reach_m 內即可（相機看得到，車身不用壓上去）
        target = passable & (distance_transform_edt(~frontier) * res <= max(reach_m, clear_m + res))
    if not target.any():
        return None

    prev = {s: None}
    q = deque([s])
    while q:
        c = q.popleft()
        if target[c]:
            path = []
            while c is not None:
                path.append((float(cx[c[1]]), float(cy[c[0]])))
                c = prev[c]
            path.reverse()
            return path, path[-1]
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            n_ = (c[0] + di, c[1] + dj)
            if 0 <= n_[0] < g.shape[0] and 0 <= n_[1] < g.shape[1] and passable[n_] and n_ not in prev:
                prev[n_] = c
                q.append(n_)
    return None


class Explorer(WallFollower):
    """介面和 WallFollower 相同（AutoPilot 呼叫 command），另外要用 observe() 給地圖和位姿。"""

    def __init__(self, wall: WallConfig | None = None, cfg: ExploreConfig | None = None):
        self.ex = cfg or ExploreConfig()
        self.restart()
        super().__init__(wall)

    def restart(self) -> None:
        """整輪重新開始（跨停止 / 再按開始保留的記憶）。"""
        self.trail: list[tuple[float, float]] = []   # 每 0.1 m 一點
        self.lap = LapDetector()
        self.skip: list[tuple[float, float]] = []
        self.gain: deque = deque()                   # (路程, 看過的格子數)
        self.travelled = 0.0
        self.finished = False

    def reset(self) -> None:
        """停下再開：只清掉進行中的動作。"""
        super().reset()
        self.mode = "follow"        # follow / look / goto / home
        self.turned = 0.0
        self.look_deg = 85.0        # 左看 85°；到了灰色區域旁轉一圈
        self.last_yaw = None
        self.next_left = 0.0        # 路程超過這個才可以再左轉
        self.path, self.target, self.target_t, self.plan_t = None, None, 0.0, -1e9
        self.obs = None
        self.now = 0.0
        self.gain.clear()
        self.lap.reset()

    def observe(self, grid, origin_xy, res, xy, yaw, now: float) -> None:
        if not self.trail or math.dist(xy, self.trail[-1]) >= 0.1:
            if self.trail and math.dist(xy, self.trail[-1]) < 0.4:
                self.travelled += math.dist(xy, self.trail[-1])
            self.trail.append((float(xy[0]), float(xy[1])))
        if self.last_yaw is not None:
            self.turned += math.atan2(math.sin(yaw - self.last_yaw), math.cos(yaw - self.last_yaw))
        self.last_yaw = yaw
        self.obs = (grid, origin_xy, res, (float(xy[0]), float(xy[1])), yaw)
        self.now = now

    # --- 判斷 ---------------------------------------------------------------
    def _visited(self, p) -> bool:
        return any(math.dist(p, q) < self.ex.visited_m for q in self.trail[:-15])   # 最近 1.5 m 不算

    def _clearance_around(self) -> float:
        grid, origin, res, xy, _ = self.obs
        r = int(0.5 / res) + 1
        ci, cj = int((xy[1] - origin[1]) / res), int((xy[0] - origin[0]) / res)
        i0, j0 = max(ci - r, 0), max(cj - r, 0)
        ii, jj = np.nonzero(grid[i0:ci + r + 1, j0:cj + r + 1] == OCCUPIED)
        if len(ii) == 0:
            return 9.0
        return float(np.hypot(origin[0] + (jj + j0 + 0.5) * res - xy[0], origin[1] + (ii + i0 + 0.5) * res - xy[1]).min())

    def _stale(self) -> bool:
        known = int(np.count_nonzero(self.obs[0] != UNKNOWN))
        if not self.gain or self.travelled - self.gain[-1][0] >= 0.1:
            self.gain.append((self.travelled, known))
        while len(self.gain) > 1 and self.travelled - self.gain[1][0] >= self.ex.stale_m:
            self.gain.popleft()
        return self.travelled - self.gain[0][0] >= self.ex.stale_m and known - self.gain[0][1] < self.ex.stale_cells

    def _plan(self, goal_xy=None):
        grid, origin, res, xy, _ = self.obs
        return plan_path(grid, origin, res, xy, goal_xy=goal_xy, skip=self.skip, clear_m=self.ex.clear_m,
                         min_frontier=self.ex.min_frontier,
                         reach_m=self.ex.reach_m if goal_xy is None else self.HOME_REACH_M)

    def _go_explore(self) -> bool:
        """去下一個灰色區域；沒有就回出發點。"""
        r = self._plan()
        if r is not None:
            self.mode, (self.path, self.target) = "goto", r
        else:
            r = self._plan((0.0, 0.0))
            if r is None:       # 沒有灰色區域可去，也規劃不回出發點：原地停
                self.finished = True
                self.mode, self.path, self.target = "home", [self.obs[3]], self.obs[3]
                return True
            self.mode, (self.path, self.target) = "home", r
        self.target_t = self.plan_t = self.now
        return True

    HOME_REACH_M = 0.15

    def _back_to_follow(self) -> None:
        self.mode, self.path, self.target = "follow", None, None
        self.gain.clear()
        self.lap.reset()
        self.found = False          # 重新找左邊的牆

    # --- 指令 ---------------------------------------------------------------
    def command(self, center: float, left_ahead: float, left_m: float | None, front_m: float | None) -> tuple[float, float]:
        c, ex = self.cfg, self.ex
        if self.finished:
            self.state = "掃描完成"
            return 0.0, 0.0
        if self.obs is None:                # 還沒有地圖或位姿：只沿牆
            return super().command(center, left_ahead, left_m, front_m)
        grid, origin, res, xy, yaw = self.obs

        if self.mode == "look":
            if self.turned < math.radians(self.look_deg):
                self.state = "原地左轉看左邊" if self.look_deg < 180 else "原地轉一圈掃描"
                return 0.0, c.turn_w
            self.mode = "follow"
            self.next_left = self.travelled + ex.cooldown_m
            self.found = False

        if self.mode in ("goto", "home"):
            return self._follow_path(center, xy, yaw)

        stale = self._stale()
        lap = self.lap.update(xy, self.found)
        if (stale or lap) and self.travelled > 3.0 and self._go_explore():
            if self.finished:
                self.state = "掃描完成"
                return 0.0, 0.0
            return self._follow_path(center, xy, yaw)

        front_blocked = center < c.front_m or (front_m is not None and front_m < c.map_front_m)
        if not front_blocked and not self.turning and self.travelled >= self.next_left and self._clearance_around() > ex.spin_clear_m:
            view = left_view(grid, origin, res, xy, yaw, ex.look_m)
            probe = (xy[0] + 0.6 * math.cos(yaw + math.pi / 2), xy[1] + 0.6 * math.sin(yaw + math.pi / 2))
            wide = passage_width(grid, origin, res, xy, yaw + math.pi / 2) >= ex.min_width_m
            if wide and (view == "unknown" or (view == "open" and not self._visited(probe))):
                self.mode, self.turned, self.look_deg = "look", 0.0, 85.0
                self.state = "原地左轉看左邊"
                return 0.0, c.turn_w

        if passage_width(grid, origin, res, xy, yaw) < ex.min_width_m:      # 前面是窄縫：當成擋住
            front_m = 0.0
        v, w = super().command(center, left_ahead, left_m, front_m)
        if front_m == 0.0 and self.turning:
            self.state = "前面太窄，右轉"
        if self.state == "左邊沒牆，往左繞" and self._visited((xy[0] + 0.6 * math.cos(yaw + math.pi / 2),
                                                        xy[1] + 0.6 * math.sin(yaw + math.pi / 2))):
            self.state = "左邊走過了，直走"
            return c.v, 0.0
        return v, w

    def _follow_path(self, center: float, xy, yaw: float) -> tuple[float, float]:
        c, ex = self.cfg, self.ex
        arrived = math.dist(xy, self.target) <= 0.15
        if self.mode == "home" and (arrived or math.hypot(*xy) <= 0.2):
            self.finished, self.state = True, "掃描完成"
            return 0.0, 0.0
        if arrived or self.now - self.target_t > ex.target_s:
            if self.mode == "goto":
                self.skip.append(self.target)
            self._back_to_follow()
            if arrived and self._clearance_around() > ex.spin_clear_m:     # 和自動補掃一樣：到定點轉一圈看
                self.mode, self.turned, self.look_deg = "look", 0.0, 350.0
                self.state = "原地轉一圈掃描"
                return 0.0, c.turn_w
            self.state = "到了灰色區域旁" if arrived else "去不到，換地方"
            return 0.0, c.turn_w if arrived else -c.turn_w
        if self.now - self.plan_t >= 1.5:
            self.plan_t = self.now
            r = self._plan(None if self.mode == "goto" else (0.0, 0.0))
            if r is None:
                self._back_to_follow()
                return 0.0, -c.turn_w
            path, target = r
            if math.dist(target, self.target) > 0.5:
                self.target_t = self.now        # 換了目標才重新計時
            self.path, self.target = path, target
        i = int(np.argmin([math.dist(xy, p) for p in self.path]))
        ahead = next((p for p in self.path[i:] if math.dist(xy, p) >= 0.3), self.path[-1])
        err = math.atan2(ahead[1] - xy[1], ahead[0] - xy[0]) - yaw
        err = math.atan2(math.sin(err), math.cos(err))
        self.state = "去灰色區域" if self.mode == "goto" else "回出發點"
        if abs(err) > 0.6:
            return 0.0, math.copysign(c.turn_w, err)
        if center < ex.front_m:
            self.state += "（前方擋住）"
            return 0.0, math.copysign(c.turn_w, err) if abs(err) > 0.1 else -c.turn_w
        return c.v, max(-c.max_w, min(c.max_w, 1.5 * err))
