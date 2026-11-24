"""自動駕駛的決策（更新紀錄 073）：行為模仿模型（drive/train_policy.py）決定 左 / 直 / 右，
單目深度安全層（drive/depth_safety.py）決定能不能往前。不依賴 ROS：即時節點 drive/auto_drive.py 和離線重播 drive/auto_replay.py 共用。

每張畫面：
  1. 模型 → 三類機率；指數平滑（時間常數 ema_s），要換類別時新類別的機率要比目前的多 margin（遲滯），不會左右來回抖。
  2. 類別 → 指令：直 = (v_fwd, 0)；左 / 右 = (turn_v, ±turn_w)。人遙控的轉彎幾乎都是原地轉（data_v2：v 中位數 0、|w| 0.5），
     所以預設 turn_v 0、turn_w 0.5。
  3. 深度安全層：學生深度模型 → 地板校正（逆深度兩參數，depth_safety.floor_fit）→ 前方 左 / 中 / 右 最近障礙；中間比 stop_m 近就不准往前（只留轉向，
     模型說直走時轉向較空的一側，被擋住期間方向固定），離開要比 stop_m 再遠 release_m 才放行。

RunGate：啟用訊號的 deadman（遙控網頁每 50 ms 送一次，enable_timeout 內沒收到就停）、單次時間上限、畫面中斷時停車。
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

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
    floor: tuple[float, float] | None = None   # 地板校正 (a, b)：1/真實 = a/模型 + b
    ms: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        d = {"v": round(self.v, 3), "w": round(self.w, 3), "raw_cls": self.raw_cls, "cls": self.cls,
             "p": [round(x, 3) for x in self.p], "p_smooth": [round(x, 3) for x in self.p_smooth],
             "blocked": self.blocked, "ms": {k: round(v, 1) for k, v in self.ms.items()}}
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

    def reset(self) -> None:
        self.smoother.reset()
        self.block_side = None

    def guard(self, v: float, w: float, cl: Clearance) -> tuple[float, float, bool]:
        stop = self.cfg.stop_m + (self.cfg.release_m if self.block_side is not None else 0.0)
        if cl.center < stop and v > 0:
            if self.block_side is None:
                self.block_side = 1.0 if cl.left >= cl.right else -1.0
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
        cl, blocked, ab = None, False, None
        if self.depth is not None:
            d = self.depth(np.ascontiguousarray(bgr[..., ::-1]))
            t2 = time.perf_counter()
            ab = self.floor.update(floor_fit(d, self.geo))
            cl = clearance(apply_floor_fit(d, *ab), self.geo, 1.0)
            v, w, blocked = self.guard(v, w, cl)
            ms["depth"] = 1000 * (t2 - t1)
            ms["clearance"] = 1000 * (time.perf_counter() - t2)
        return Decision(v, w, int(raw), cls, [float(x) for x in p], [float(x) for x in self.smoother.p], cl, blocked, ab, ms)


class RunGate:
    """什麼時候可以送自動駕駛的指令。update(now) → (狀態, 是否剛停)：
      idle    沒有啟用（遙控網頁沒開、沒按開始、超過 enable_timeout 沒收到）：不發布，讓遙控網頁控制
      running 可以開：發布模型的指令
      stale   啟用中但畫面超過 stale_s 沒更新：發布 0
      done    這次跑滿 max_run_s：停車，要先關掉再開才會重新開始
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
        return None if self.t_start is None else max(self.max_run_s - (now - self.t_start), 0.0)

    def update(self, now: float) -> tuple[str, bool]:
        if not (self.req and now - self.req_t <= self.enable_timeout):
            self.t_start, self.done = None, False
            state = "idle"
        elif self.done:
            state = "done"
        else:
            if self.t_start is None:
                self.t_start = now
            if now - self.t_start > self.max_run_s:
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
