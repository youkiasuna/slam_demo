"""自動駕駛的決策（更新紀錄 073）：行為模仿模型（drive/train_policy.py）決定 左 / 直 / 右，
單目深度安全層（drive/depth_safety.py）決定能不能往前。不依賴 ROS：即時節點 drive/auto_drive.py 和離線重播 drive/auto_replay.py 共用。

每張畫面：
  1. 模型 → 三類機率；指數平滑（時間常數 ema_s），要換類別時新類別的機率要比目前的多 margin（遲滯），不會左右來回抖。
  2. 類別 → 指令：直 = (v_fwd, 0)；左 / 右 = (turn_v, ±turn_w)。人遙控的轉彎幾乎都是原地轉（data_v2：v 中位數 0、|w| 0.5），
     所以預設 turn_v 0、turn_w 0.5。
  2b. 接近距離（approach_m > 0，074）：前方中間比 approach_m 遠時一律直走，比它近才照模型的方向原地轉；轉向一開始方向就固定，
     轉到前方比 approach_m + release_m 遠才停。2026-11-24 實車第一次：模型在前方 2 m 內沒東西時也一直原地轉（送出的指令 409 筆原地轉、
     134 筆直走，第二次全是原地轉、左右交替），因為示範時人多半離障礙 1–2 m 就轉，使用者要它靠近一點再轉。
  3. 深度安全層：學生深度模型 → 地板校正（逆深度兩參數，depth_safety.floor_fit）→ 前方 左 / 中 / 右 最近障礙；中間比 stop_m 近就不准往前（只留轉向，
     模型說直走時轉向較空的一側，被擋住期間方向固定），離開要比 stop_m 再遠 release_m 才放行。

074 實車第一天後加的：
  - 轉向選邊：要轉的那一側 side_min_m 內有東西、另一側比較空時改轉另一側（原地轉時車角會掃到旁邊的椅腳）
  - 卡住偵測（StuckDetector）：一直在直走、畫面 0.5 s 前後幾乎沒變（80×60 灰階平均差 < 4，連續 3 張）→ 原地轉向較空的一側
    escape_s 秒。2026-11-24 頂住反光金屬櫃時深度估 0.66–0.95 m、IMU 減速度和平常直走分不出來，停住後畫面差 2.4
    （正常直走 822 張的 1% 分位 7.3）
  - SpinPulser：原地轉改成「轉 on_s、停 off_s」。畫面平均晚 0.26 s（90% 0.54 s）、實際轉速約 65°/s，連續轉時看到「前方空了」
    已經多轉 20–40°；停的時候拍的畫面清楚、較新，多轉的角度約一個「轉」的長度
  - 卡住偵測只在真的送出指令時算（set_active）：待命時車子沒動、模型照樣說直走，第一次上車時一按開始就誤判卡住、左轉 55°
  - coast()：畫面晚到時（手機 WiFi 一陣一陣，平均晚 0.27 s、最多 0.67 s），只有「上一張看到的前方空間 − 這段時間走的距離」
    還大於 stop_m 才繼續往前

RunGate：啟用訊號的 deadman（遙控網頁每 50 ms 送一次，enable_timeout 內沒收到就停）、單次時間上限、畫面中斷時停車。
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drive.depth_safety import (Clearance, FloorFitFilter, Geometry, apply_floor_fit, clearance, floor_fit,  # noqa: E402
                                 safe_command)

CLASS_NAMES = ("左", "直", "右")


@dataclass
class PilotConfig:
    v_fwd: float = 0.15       # 直走的速度（m/s）；人遙控時是 0.25
    turn_w: float = 0.5       # 轉彎的角速度（rad/s）
    turn_v: float = 0.0       # 轉彎時的線速度（0 = 原地轉，和訓練資料一樣）
    ema_s: float = 0.3        # 機率平滑的時間常數（s）
    margin: float = 0.15      # 換類別的遲滯
    stop_m: float = 0.35      # 前方中間比這個近：不准往前
    release_m: float = 0.10   # 被擋住後，要比 stop_m 再遠這麼多才放行
    approach_m: float = 0.0   # > 0：前方中間比這個遠時直走，近了才照模型轉（0 = 完全照模型）
    side_min_m: float = 0.30  # 要轉的那一側這麼近有東西、另一側較空時改轉另一側
    side_near_m: float = 0.0  # 141+：左或右比這近時不套用「前方空就直走」，照模型轉、且轉離近的那側（0 = 關，142）
    goal_w: float = 0.3       # 146：往未知區域偏的最大角速度（rad/s，邊走邊轉）；起始值，沒有量測依據
    stuck_diff: float = 4.0   # 卡住偵測：0.5 s 前後畫面平均差（0–255）低於這個
    escape_s: float = 1.5     # 卡住後原地轉幾秒


class SteerSmoother:
    """三類機率的指數平滑 + 換類別的遲滯。"""

    def __init__(self, ema_s: float = 0.3, margin: float = 0.15):
        self.ema_s, self.margin = ema_s, margin
        self.reset()

    def reset(self) -> None:
        self.p: np.ndarray | None = None
        self.t: float | None = None
        self.cls = 1

    def update(self, t: float, p) -> int:
        p = np.asarray(p, dtype=np.float64)
        if self.p is None:
            self.p = p.copy()
        else:
            dt = max(t - self.t, 0.0)
            a = 1.0 - math.exp(-dt / self.ema_s) if self.ema_s > 0 else 1.0
            self.p = (1 - a) * self.p + a * p
        self.t = t
        best = int(self.p.argmax())
        if best != self.cls and self.p[best] - self.p[self.cls] >= self.margin:
            self.cls = best
        return self.cls


def coast(v: float, w: float, center: float | None, age_s: float, stop_m: float) -> tuple[float, float]:
    """畫面已經舊了 age_s 秒：往前走的話，上一張看到的前方空間扣掉這段時間走的距離要還大於 stop_m，否則只留轉向。"""
    if v > 0 and center is not None and center - v * age_s < stop_m:
        return 0.0, w
    return v, w


class SpinPulser:
    """原地轉（v = 0、|w| > 0.05）時「轉 on_s 秒、停 off_s 秒」交替；off_s ≤ 0 時不變。"""

    def __init__(self, on_s: float = 0.3, off_s: float = 0.4):
        self.on, self.off = on_s, off_s
        self.start: float | None = None
        self.side = 0.0

    def apply(self, now: float, v: float, w: float) -> tuple[float, float]:
        spinning = abs(v) < 1e-6 and abs(w) > 0.05
        if not spinning or self.off <= 0:
            self.start = None
            return v, w
        if self.start is None or (w > 0) != (self.side > 0):
            self.start, self.side = now, w
        return (v, w) if (now - self.start) % (self.on + self.off) < self.on else (0.0, 0.0)


class StuckDetector:
    """一直在直走、畫面卻幾乎不變 → 卡住（頂到偵測不到的東西）。"""

    def __init__(self, thresh: float = 4.0, lag_s: float = 0.5, min_fwd_s: float = 0.6, need: int = 3):
        self.thresh, self.lag, self.min_fwd, self.need = thresh, lag_s, min_fwd_s, need
        self.hist: list[tuple[float, np.ndarray]] = []
        self.fwd_since: float | None = None
        self.count = 0

    def reset(self) -> None:
        self.hist, self.fwd_since, self.count = [], None, 0

    def update(self, t: float, gray: np.ndarray, forward: bool) -> bool:
        """gray：80×60 灰階；forward：上一個送出的指令是不是往前。"""
        self.hist.append((t, gray.astype(np.float32)))
        while len(self.hist) > 2 and self.hist[1][0] <= t - self.lag:
            self.hist.pop(0)
        if not forward:
            self.fwd_since, self.count = None, 0
            return False
        self.fwd_since = t if self.fwd_since is None else self.fwd_since
        old_t, old = self.hist[0]
        if t - self.fwd_since < self.min_fwd or t - old_t < self.lag * 0.8:
            return False
        self.count = self.count + 1 if float(np.abs(gray - old).mean()) < self.thresh else 0
        return self.count >= self.need


def class_command(cls: int, cfg: PilotConfig) -> tuple[float, float]:
    if cls == 0:
        return cfg.turn_v, cfg.turn_w
    if cls == 2:
        return cfg.turn_v, -cfg.turn_w
    return cfg.v_fwd, 0.0


@dataclass
class Decision:
    v: float
    w: float
    raw_cls: int                  # 這張畫面模型的判斷
    cls: int                      # 平滑 + 遲滯後的判斷
    p: list[float]
    p_smooth: list[float]
    clearance: Clearance | None = None
    blocked: bool = False         # 安全層有沒有改指令
    held: bool = False            # 接近距離：模型說轉彎但前方還空，改成直走
    stuck: bool = False           # 卡住偵測觸發、正在原地轉脫困
    floor: tuple[float, float] | None = None   # 地板校正 (a, b)：1/真實 = a/模型 + b
    ms: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        d = {"v": round(self.v, 3), "w": round(self.w, 3), "raw_cls": self.raw_cls, "cls": self.cls,
             "p": [round(x, 3) for x in self.p], "p_smooth": [round(x, 3) for x in self.p_smooth],
             "blocked": self.blocked, "held": self.held, "stuck": self.stuck, "ms": {k: round(v, 1) for k, v in self.ms.items()}}
        if self.clearance is not None:
            d["clearance"] = {k: round(getattr(self.clearance, k), 3) for k in ("left", "center", "right")}
            d["floor"] = [round(x, 3) for x in self.floor]
        return d


class AutoPilot:
    """policy：BGR → (類別, 三類機率)；depth：RGB → 公尺深度（None = 不用安全層）。"""

    def __init__(self, policy, depth=None, geometry: Geometry | None = None, cfg: PilotConfig | None = None):
        self.policy, self.depth, self.geo = policy, depth, geometry
        self.cfg = cfg or PilotConfig()
        self.smoother = SteerSmoother(self.cfg.ema_s, self.cfg.margin)
        self.floor = FloorFitFilter()
        self.block_side: float | None = None    # 被擋住期間的轉向（固定，不會左右換）
        self.turn_side: float | None = None     # 接近距離內開始轉向後的方向（固定到前方夠空）
        self.stuck = StuckDetector(self.cfg.stuck_diff)
        self.escape_until = -1e9
        self.escape_side = 1.0
        self.last_forward = False
        self.active = True        # 指令有沒有真的送出（即時節點在待命時設 False；離線重播一直是 True）

    def set_active(self, active: bool) -> None:
        """待命時：卡住偵測、轉向方向、脫困都歸零（車子沒動、畫面不變不是卡住）。"""
        self.active = active
        if not active:
            self.stuck.reset()
            self.last_forward = False
            self.escape_until = -1e9
            self.turn_side = self.block_side = None
            if self.wall is not None:
                self.wall.reset()

    def reset(self) -> None:
        self.smoother.reset()
        if self.wall is not None:
            self.wall.reset()
        self.block_side = None
        self.turn_side = None
        self.stuck.reset()
        self.escape_until = -1e9
        self.last_forward = False

    wall = None          # 164：WallFollower（沿左牆走）；有它時模型判斷、接近距離、往未知偏都不用
    wall_obs = (None, None)   # (地圖上左邊距離, 地圖上前方距離)

    goal_heading: float | None = None   # 146：想去的方向相對車頭（rad，正 = 左）；None = 不偏，照舊直走

    def goal_turn(self, cl: Clearance) -> float:
        """前方空、要直走時往目標方向偏多少。那一側沒有 approach_m 的空間就不偏。"""
        h = self.goal_heading
        if h is None or abs(h) < math.radians(15) or (cl.left if h > 0 else cl.right) < self.cfg.approach_m:
            return 0.0
        return max(-self.cfg.goal_w, min(self.cfg.goal_w, 0.8 * h))

    def pick_side(self, want: float, cl: Clearance, near_m: float | None = None) -> float:
        """想轉 want（+1 左、−1 右）；那一側 side_min_m 內有東西、另一側較空時改轉另一側。"""
        mine, other = (cl.left, cl.right) if want > 0 else (cl.right, cl.left)
        return -want if mine < (self.cfg.side_min_m if near_m is None else near_m) and other > mine else want

    def approach(self, v: float, w: float, cls: int, cl: Clearance) -> tuple[float, float, bool]:
        """接近距離：回傳 (v, w, 是否把模型的轉彎改成直走)。"""
        limit = self.cfg.approach_m + (self.cfg.release_m if self.turn_side is not None else 0.0)
        near_m = self.cfg.side_near_m + (self.cfg.release_m if self.turn_side is not None else 0.0)
        near = self.cfg.side_near_m > 0 and min(cl.left, cl.right) < near_m
        if cl.center >= limit and not near:
            self.turn_side = None
            return self.cfg.v_fwd, self.goal_turn(cl), cls != 1
        if self.turn_side is None:
            if cls == 1:                    # 近了但模型說直走：照走，stop_m 由安全層接手
                return v, w, False
            self.turn_side = self.pick_side(1.0 if cls == 0 else -1.0, cl, near_m if near else None)
        return self.cfg.turn_v, self.turn_side * self.cfg.turn_w, False

    def guard(self, v: float, w: float, cl: Clearance) -> tuple[float, float, bool]:
        stop = self.cfg.stop_m + (self.cfg.release_m if self.block_side is not None else 0.0)
        if cl.center < stop and v > 0:
            if self.block_side is None:
                self.block_side = 1.0 if cl.left >= cl.right else -1.0
            if abs(w) > 0.05:                # 模型自己要轉：方向一樣避開旁邊很近的東西
                w = self.pick_side(1.0 if w > 0 else -1.0, cl) * abs(w)
            return safe_command(v, w, cl, stop, self.cfg.turn_w, self.block_side)
        if cl.center >= stop:
            self.block_side = None
        return v, w, False

    def step(self, t: float, bgr: np.ndarray) -> Decision:
        t0 = time.perf_counter()
        raw, p = self.policy(bgr)
        t1 = time.perf_counter()
        cls = self.smoother.update(t, p)
        v, w = class_command(cls, self.cfg)
        ms = {"policy": 1000 * (t1 - t0)}
        cl, blocked, held, ab, stuck = None, False, False, None, False
        small = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (80, 60), interpolation=cv2.INTER_AREA)
        if self.stuck.update(t, small, self.last_forward and self.active):
            self.stuck.reset()
            self.escape_until = t + self.cfg.escape_s
            self.escape_side = None
        if self.depth is not None:
            d = self.depth(np.ascontiguousarray(bgr[..., ::-1]))
            t2 = time.perf_counter()
            ab = self.floor.update(floor_fit(d, self.geo))
            cl = clearance(apply_floor_fit(d, *ab), self.geo, 1.0)
            if self.wall is not None and self.active:
                v, w = self.wall.command(cl.center, cl.left, *self.wall_obs)
            elif self.cfg.approach_m > 0:
                v, w, held = self.approach(v, w, cls, cl)
            v, w, blocked = self.guard(v, w, cl)
            ms["depth"] = 1000 * (t2 - t1)
            ms["clearance"] = 1000 * (time.perf_counter() - t2)
        if t < self.escape_until:
            if self.escape_side is None:
                self.escape_side = 1.0 if cl is None or cl.left >= cl.right else -1.0
            v, w, stuck, held = self.cfg.turn_v, self.escape_side * self.cfg.turn_w, True, False
        self.last_forward = v > 0
        return Decision(v, w, int(raw), cls, [float(x) for x in p], [float(x) for x in self.smoother.p], cl, blocked, held, stuck, ab, ms)


class RunGate:
    """什麼時候可以送自動駕駛的指令。update(now) → (狀態, 是否剛停)：
      idle    沒有啟用（遙控網頁沒開、沒按開始、超過 enable_timeout 沒收到）：不發布，讓遙控網頁控制
      running 可以開：發布模型的指令
      stale   啟用中但畫面超過 stale_s 沒更新：發布 0
      done    這次跑滿 max_run_s（<= 0 = 不限時，165）或被設成完成：停車，要先關掉再開才會重新開始
    「剛停」= 從 running / stale 變成 idle / done，這時要送一次 0。"""

    def __init__(self, enable_timeout: float = 0.5, max_run_s: float = 30.0, stale_s: float = 0.5):
        self.enable_timeout, self.max_run_s, self.stale_s = enable_timeout, max_run_s, stale_s
        self.req, self.req_t = False, -1e9
        self.frame_t: float | None = None
        self.t_start: float | None = None
        self.done = False
        self.state = "idle"

    def on_enable(self, on: bool, now: float) -> None:
        self.req, self.req_t = bool(on), now

    def on_frame(self, now: float) -> None:
        self.frame_t = now

    def remaining(self, now: float) -> float | None:
        if self.t_start is None or self.max_run_s <= 0:
            return None
        return max(self.max_run_s - (now - self.t_start), 0.0)

    def update(self, now: float) -> tuple[str, bool]:
        if not (self.req and now - self.req_t <= self.enable_timeout):
            self.t_start, self.done = None, False
            state = "idle"
        elif self.done:
            state = "done"
        else:
            if self.t_start is None:
                self.t_start = now
            if self.max_run_s > 0 and now - self.t_start > self.max_run_s:
                self.done, state = True, "done"
            elif self.frame_t is None or now - self.frame_t > self.stale_s:
                state = "stale"
            else:
                state = "running"
        stopped = self.state in ("running", "stale") and state in ("idle", "done")
        self.state = state
        return state, stopped


def load_pilot(policy_ckpt: Path, depth_ckpt: Path | None, car_yaml: Path, cfg: PilotConfig | None = None,
               device: str = "cuda") -> AutoPilot:
    """讀模型：行為模仿（train_policy 的 best.pt）+ 學生深度模型（depth/distill）+ hw/car.yaml 的鏡頭高度、俯仰與內參。"""
    from drive.train_policy import SteerPolicy
    policy = SteerPolicy(policy_ckpt, device)
    depth = geo = None
    if depth_ckpt:
        import yaml
        sys.path.insert(0, str(ROOT / "depth"))
        from distill.student import StudentDepth
        from hw.make_car_manifest import build_manifest
        depth = StudentDepth(depth_ckpt, device)
        geo = Geometry.from_manifest(build_manifest(yaml.safe_load(car_yaml.read_text(encoding="utf-8"))))
    return AutoPilot(policy, depth, geo, cfg)
