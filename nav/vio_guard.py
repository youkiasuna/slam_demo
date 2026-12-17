"""VIO 健康監測與失效恢復（指令鏈最後一關）。

指令鏈：collision monitor → /cmd_vel_safe → vio_guard → /cmd_vel；遙控（hw/teleop_*.py）發 /cmd_vel_teleop → vio_guard（094）

偵測：比較 VIO 估計的車速（/slam/odom）與實際下達的速度指令。單目 VIO 發散時出現過「車子停了，VIO 還以為在動」
（更新紀錄 013：指令 0、VIO 估計 0.35–0.38 m/s）。視窗內兩者平均差持續超過門檻，或 VIO 輸出中斷，就判定失效。

從建圖圈開始就監測（更新紀錄 017）：建圖圈的資料收集駕駛也經過這裡，失效時一樣停車；
live_mapper 與 relocalizer 收到 reset 後丟掉失效前 rollback_s 秒的地圖資料與關鍵幀。

恢復：
  1. 指令歸零，發布 /vio_guard/reset
  2. 結束目前的 OpenVINS（閉環腳本用迴圈包住它，會自動重啟；車子靜止時由 ZUPT 初始化）
  3. slam_tf_bridge 收到 reset 後重新計算高度修正、等待重新錨定；relocalizer 進入全域模式求絕對位姿
  4. 收到 /slam/anchored 後恢復輸出、清除 costmap；recover_timeout_s 內沒重新錨定就從 1. 重來
     恢復期間車子只停著或原地轉，新的 VIO 位置卻漂超過 recover_drift_m 時也從 1. 重來（`RecoveryDrift`，更新紀錄 028）
  恢復期間的指令由這裡發出（不轉發控制器）：新的 VIO 開始輸出後先停 scan_after_s 秒；還沒錨定就原地掃描，
  每次轉約 30° 再停 scan_pause_s 秒，最多一圈，找一個看得到已建關鍵幀的方向（更新紀錄 018：在建圖圈沒看過的
  房間內部或轉角，當下的畫面對不上任何關鍵幀，全域重新定位一直「PnP 內點太少」）。

靜止提示（更新紀錄 018）：恢復期間送出的指令為 0 超過 settle_s 秒，就以 20 Hz（牆鐘）發布
/ov_msckf/stationary_hint = true，OpenVINS（patches/open_vins_stationary_hint.patch）據此強制 ZUPT。
影像雜訊讓 KLT 視差在靜止時常常 > 0.05 px，ZUPT 不觸發，停著等重新定位的 VIO 會發散（停車 60 秒漂 293 m；有提示時 6 mm）。
只在恢復期間使用：連續 ZUPT 時 OpenVINS 會清掉那段的特徵量測，開頭靜止與每次到點停車也全程強制的話，
起步時幾乎沒有視覺約束，位姿會跳（demo_interior8 起步跳 0.84 m；沒有提示時起步最大單步 0.07–0.16 m）。

正常導航中也會用，但只在 VIO 已經開始發散時（更新紀錄 019）：車子確定靜止、VIO 卻估出 > still_drift_mps 的速度，
就啟用提示直到下一次送出非 0 指令（`StillDriftLatch`）。車子動過之後才用（開頭靜止時不用）。demo_interior10 車子被 collision monitor 擋住停下後，
VIO 估計的速度在 6 秒內從 0.07 線性增加到 0.24 m/s（真值 0），被判定失效；VIO 沒在漂時不介入，不影響起步。

原地轉提示（更新紀錄 034）：送出的線速度已歸零 stationary_settle_s 秒、角速度不為 0（恢復掃描、Nav2 的原地轉）時，
以 20 Hz 發布 /ov_msckf/rotating_hint = true，OpenVINS（patches/open_vins_rotation_hint.patch）據此只約束 IMU 線速度為 0
（IMU 在旋轉中心）。原地轉幾乎沒有視差，剛重啟的 VIO 在恢復掃描中常漂 0.3–1 m（更新紀錄 028）。

注意：OpenVINS 原版在「靜止中初始化、之後一直 ZUPT」時不會發布位姿（initialized() 要等第一次 MSCKF 更新），
恢復時車子是停著的，需要 patches/open_vins_zupt_output.patch。
"""

from __future__ import annotations

import math
import os
import signal
from collections import deque
from pathlib import Path

import rclpy
from geometry_msgs.msg import Twist
from nav2_msgs.srv import ClearEntireCostmap
from nav_msgs.msg import OccupancyGrid, Odometry
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from action_msgs.msg import GoalStatus, GoalStatusArray
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Imu
from std_msgs.msg import Bool, Empty, String


class SpeedMismatchDetector:
    """在 window_s 秒的視窗內，若 VIO 速度平均比指令速度平均多出 margin 以上（且視窗資料足夠），判定失效。"""

    def __init__(self, window_s: float = 1.5, margin: float = 0.15, min_samples: int = 10):
        self.window_s, self.margin, self.min_samples = window_s, margin, min_samples
        self.vio: deque[tuple[float, float]] = deque()
        self.cmd: deque[tuple[float, float]] = deque()

    def add_vio(self, t: float, speed: float) -> None:
        self.vio.append((t, speed))
        self._trim(t)

    def add_cmd(self, t: float, speed: float) -> None:
        self.cmd.append((t, speed))
        self._trim(t)

    def _trim(self, now: float) -> None:
        for q in (self.vio, self.cmd):
            while q and now - q[0][0] > self.window_s:
                q.popleft()

    def reset(self) -> None:
        self.vio.clear()
        self.cmd.clear()

    def faulty(self) -> bool:
        if len(self.vio) < self.min_samples or len(self.cmd) < 3:
            return False
        # 視窗要涵蓋足夠的時間，避免剛開始資料太少就誤判
        if self.vio[-1][0] - self.vio[0][0] < 0.8 * self.window_s:
            return False
        mean_vio = sum(s for _, s in self.vio) / len(self.vio)
        mean_cmd = sum(s for _, s in self.cmd) / len(self.cmd)
        return mean_vio - mean_cmd > self.margin


class SlowVioDetector:
    """車子在動、VIO 卻以為快停了：window_s 秒內指令速度平均 ≥ min_cmd，VIO 速度平均 < ratio × 指令平均就判定失效。
    低速時單目 VIO 常把車速低估（尺度塌縮），SpeedMismatchDetector 只抓「VIO 比指令快」抓不到：
    b6_gt4 真值 0.08 m/s、VIO 估 0.01–0.06，24 秒漂了 1.64 m 才因為最後暴衝被抓到，期間寫進地圖的牆是錯的（更新紀錄 021）。"""

    def __init__(self, window_s: float = 4.0, min_cmd: float = 0.06, ratio: float = 0.6, cmd_gap_s: float = 0.3):
        self.window_s, self.min_cmd, self.ratio, self.cmd_gap_s = window_s, min_cmd, ratio, cmd_gap_s
        self.inner = SpeedMismatchDetector(window_s, 0.0, min_samples=20)

    def add_vio(self, t: float, speed: float) -> None:
        self.inner.add_vio(t, speed)

    def add_cmd(self, t: float, speed: float) -> None:
        self.inner.add_cmd(t, speed)

    def reset(self) -> None:
        self.inner.reset()

    def faulty(self) -> bool:
        cmd = self.inner.cmd
        # 指令只在導航進行中才有：佇列要涵蓋夠長的時間，VIO 也只取同一段時間（b7_gt1：導航剛開始 1 s 的指令
        # 對上前 4 s 大多靜止的 VIO，誤判失效）
        if len(cmd) < 10 or cmd[-1][0] - cmd[0][0] < 0.8 * self.window_s:
            return False
        # 也只取「指令還在進來」的那段：Nav2 到點、停車時會有一段沒有指令，那段的 VIO（≈ 0）不能拿來和之前的指令比
        # （stereo057_stereo_s77：真值與 VIO 都 ≈ 0，判成尺度塌縮，更新紀錄 058）
        cmd_t = [t for t, _ in cmd]
        j, vio = 0, []
        for t, v in self.inner.vio:
            while j + 1 < len(cmd_t) and cmd_t[j + 1] <= t:
                j += 1
            if t >= cmd_t[0] and t - cmd_t[j] <= self.cmd_gap_s:
                vio.append(v)
        if len(vio) < self.inner.min_samples:
            return False
        mean_vio = sum(vio) / len(vio)
        mean_cmd = sum(c for _, c in cmd) / len(cmd)
        return mean_cmd >= self.min_cmd and mean_vio < self.ratio * mean_cmd


class StallCheck:
    """車子卡住和 VIO 尺度塌縮的分辨（123）：SlowVioDetector 判定「VIO 估的車速遠低於指令」時，看另一個速度來源
    （地板視覺里程或輪速計的 /wheel/odom），最近 window_s 秒平均也 < still_mps 就是車子真的沒動、VIO 沒錯。
    2026-12-14 實車 nav1214：馬達電力不足，指令 0.10 m/s 時車子停住（畫面光流 0.01 px/張、地板里程 0），
    VIO 估 0 是對的，卻兩次被判成尺度塌縮、重啟 OpenVINS。另一個來源的資料太舊（stale_s）或太少時不判斷，照舊當成 VIO 失效。"""

    def __init__(self, window_s: float = 1.5, still_mps: float = 0.02, stale_s: float = 0.5, min_samples: int = 5):
        self.window_s, self.still_mps, self.stale_s, self.min_samples = window_s, still_mps, stale_s, min_samples
        self.samples: deque[tuple[float, float]] = deque()

    def add(self, t: float, speed: float) -> None:
        self.samples.append((t, abs(speed)))
        while self.samples and t - self.samples[0][0] > self.window_s:
            self.samples.popleft()

    def stalled(self, t: float) -> bool:
        recent = [s for ts, s in self.samples if t - ts <= self.window_s]
        if len(recent) < self.min_samples or t - self.samples[-1][0] > self.stale_s:
            return False
        return sum(recent) / len(recent) < self.still_mps


class InputHold:
    """感測器資料停住（無線網路停頓）和 VIO 發散的分辨（145）。任一輸入超過 stale_s 沒收到就停車等待、不重啟 OpenVINS；
    資料回來後再給 grace_s 秒讓 VIO 恢復輸出。停超過 max_s 秒就不再等（回到原本的「輸出中斷」判定）。沒收過的輸入不算。
    2026-12-17 實車：ESP32 與手機資料同時晚到 3.2–3.3 s，VIO 沒有輸出而被重啟，之後要重新認位置（144）。
    grace_s、max_s 是起始值，沒有量測依據。"""

    def __init__(self, stale_s: float = 1.0, grace_s: float = 3.0, max_s: float = 30.0):
        self.stale_s, self.grace_s, self.max_s = stale_s, grace_s, max_s
        self.last: dict[str, float] = {}
        self.start: float | None = None
        self.resumed: float | None = None

    def add(self, name: str, t: float) -> None:
        self.last[name] = t

    def update(self, t: float) -> bool:
        """現在要不要停車等資料。"""
        if any(t - last > self.stale_s for last in self.last.values()):
            if self.start is None:
                self.start = t
            self.resumed = None
        elif self.start is not None:
            if self.resumed is None:
                self.resumed = t
            if t - self.resumed >= self.grace_s:
                self.start = self.resumed = None
        return self.start is not None and t - self.start < self.max_s


def scan_command(elapsed: float, after_s: float, turn_s: float, pause_s: float, max_steps: int, rate: float) -> float:
    """恢復掃描在 VIO 重新輸出後 elapsed 秒時的角速度：先停 after_s 秒，之後「轉 turn_s 秒、停 pause_s 秒」重複 max_steps 次。"""
    if elapsed < after_s:
        return 0.0
    k, phase = divmod(elapsed - after_s, turn_s + pause_s)
    return rate if k < max_steps and phase < turn_s else 0.0


def recovery_turn(t: float, recover_started: float, vio_back: float | None, blind_after_s: float,
                  scan: tuple[float, float, float, int, float]) -> float:
    """恢復期間的角速度。VIO 回來後依 scan_command（先停再掃描）；VIO 一直沒回來（重啟的 OpenVINS 初始化不了，
    例如正對沒有紋理的牆、特徵點不到 15 個）就在 blind_after_s 秒後直接掃描，轉到有紋理的方向
    （b5_gt3：停在牆前，連續 6 次重啟、每次 120 s 都沒有 VIO 位姿，更新紀錄 021）。
    掃描每轉一步會停 scan_pause_s 秒，靜止初始化只需要 1.5 s。"""
    after_s, turn_s, pause_s, steps, rate = scan
    if vio_back is not None:
        return scan_command(t - vio_back, after_s, turn_s, pause_s, steps, rate)
    if t - recover_started >= blind_after_s:
        return scan_command(t - recover_started - blind_after_s, 0.0, turn_s, pause_s, steps, rate)
    return 0.0


def manual_recovery_command(t: float, vio_back: float | None, release_s: float, op: tuple[float, float, float] | None,
                            stale_s: float, max_v: float, max_w: float) -> tuple[float, float]:
    """recovery_motion=manual（實車，090）的恢復指令 (v, w)：VIO 回來 release_s 秒前一律停車（靜止初始化要車子不動，
    12-08 實車 VIO 沒回來時原地掃描、OpenVINS 一直初始化不了）；之後才轉發遙控指令 op = (時間, v, w)，限速 max_v / max_w，
    超過 stale_s 沒有新指令就停。"""
    if vio_back is None or t - vio_back < release_s or op is None or t - op[0] > stale_s:
        return 0.0, 0.0
    return max(-max_v, min(max_v, op[1])), max(-max_w, min(max_w, op[2]))


def detection_active(t: float, started: float, first_vio: float | None, grace_s: float,
                     mismatch_grace_s: float) -> tuple[bool, bool]:
    """回傳 (速度不符偵測開啟, 其他偵測開啟)。原本全部偵測都在節點啟動後 grace_s 秒才開，但 017 起建圖圈也要監測，
    VIO 約在第 3 秒才有輸出、第 6 秒起步，寬限期涵蓋建圖圈前 20 s：b26_s3 的 VIO 在建圖圈第 7–21 s 發散、整圈漂 2.5 m
    （超過迴環修正上限被忽略），完全沒被偵測到（更新紀錄 031）。
    「VIO 比指令快」從 VIO 第一筆後 mismatch_grace_s 秒就開：b11–b26 重播 67 次，舊寬限期內會觸發的 13 次，觸發時誤差都 ≥ 0.39 m
    （12 次之後還在變大）。「VIO 比指令慢」（尺度塌縮）仍等 grace_s：剛初始化的 VIO 起步低速時常低估 3 s 再自己修正，
    舊寬限期內會觸發的 22 次有 13 次觸發時誤差 ≤ 0.2 m，速度差也和真的發散（b26_s3）一樣，分不開；輸出中斷也照舊。"""
    others = t - started >= grace_s
    return others or (first_vio is not None and t - first_vio >= mismatch_grace_s), others


class CommandDeadReckoning:
    """建圖圈起步時的位移檢查：送出的線速度指令沿 VIO 的朝向積分，和 VIO 自己的位移比。
    起步這段 VIO 的尺度與 bias 還沒收斂，常常先低估或高估速度、累積出 0.5–3 m 的誤差後才穩定（b25–b27 的 22 次裡 10 次 ≥ 0.5 m）。
    速度視窗的偵測器分不出「剛初始化時短暫低估」和真的發散，累積的位移分得出來：b11–b27 重播 78 次，差距 > 0.5 m 的
    34 次中 27 次 20 s 時誤差 ≥ 0.5 m、其餘 7 次也有 0.19–0.48 m，誤差 ≥ 0.5 m 的沒有漏掉（更新紀錄 033）。
    只看朝向用 VIO（陀螺儀主導，起步這段誤差 < 1°），速度用指令：不是輪式里程計，只在起步的短時間內當作粗略的參考。"""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.p0: tuple[float, float] | None = None
        self.dx = self.dy = 0.0
        self.last_t: float | None = None
        self.v = 0.0

    def on_command(self, v: float) -> None:
        self.v = v

    def on_pose(self, t: float, xy: tuple[float, float], yaw: float) -> float:
        """回傳 VIO 的位移和指令積分的位移差多遠（m）。"""
        if self.p0 is None:
            self.p0, self.last_t = xy, t
            return 0.0
        dt = max(t - self.last_t, 0.0)
        self.last_t = t
        self.dx += self.v * dt * math.cos(yaw)
        self.dy += self.v * dt * math.sin(yaw)
        return math.hypot(xy[0] - self.p0[0] - self.dx, xy[1] - self.p0[1] - self.dy)


def chained_scan_decision(chain_allowed: bool, chain_noscan: int, escalate_after: int) -> tuple[bool, bool, int]:
    """恢復中又失效（120 s 沒錨定、連續重啟）時要不要掃描，回傳 (掃描, 慢速, 連續不能掃描且沒錨定的次數)。
    這時 local costmap 已經換成新 VIO 的 odom 座標，和失效前的位姿對不上，不能重算距離；車子在這串恢復中沒有移動過，
    沿用第一次的判斷。不能掃描的恢復已經連續 escalate_after 次沒錨定時改用慢速掃描：失效當下的 costmap 常被發散的 VIO
    標錯（b23_s3：快照說右邊 0.14–0.21 m 有障礙物，真實最近的在左邊 0.39 m），一直不掃描就一直對不上、無限重啟（更新紀錄 027）。"""
    if chain_allowed:
        return True, False, 0
    chain_noscan += 1
    return (True, True, chain_noscan) if chain_noscan >= escalate_after else (False, False, chain_noscan)


def nearest_lethal_m(data, width: int, height: int, resolution: float) -> float:
    """rolling window local costmap（OccupancyGrid，車子在中心）上，中心到最近致命格（100）的距離；沒有則 inf。"""
    import numpy as np

    g = np.asarray(data, dtype=np.int16).reshape(height, width)
    rows, cols = np.nonzero(g == 100)
    if len(rows) == 0:
        return float("inf")
    return float(np.min(np.hypot(rows - (height - 1) / 2, cols - (width - 1) / 2)) * resolution)


def lethal_points(data, width: int, height: int, resolution: float, origin_xy):
    """OccupancyGrid 致命格（100）的中心座標 (N, 2)。"""
    import numpy as np

    g = np.asarray(data, dtype=np.int16).reshape(height, width)
    rows, cols = np.nonzero(g == 100)
    return np.stack([origin_xy[0] + (cols + 0.5) * resolution, origin_xy[1] + (rows + 0.5) * resolution], axis=1)


def clearance_from(points, xy) -> float:
    import numpy as np

    if len(points) == 0:
        return float("inf")
    return float(np.min(np.hypot(points[:, 0] - xy[0], points[:, 1] - xy[1])))


def sweep_clear(points, xy, yaw: float, dist: float, direction: int, body: float = 0.21, half_width: float = 0.19,
                margin: float = 0.03) -> bool:
    """往前（direction 1）或往後（−1）移 dist 公尺時車身掃過的矩形內沒有致命格。"""
    return rear_clear(points, xy, yaw if direction < 0 else yaw + math.pi, dist, body, half_width, margin)


def escape_direction(points, xy, yaw: float, dist: float, came_from_behind: bool) -> int:
    """卡住時往哪裡移（1 前進、−1 倒退、0 不動）。從正後方開過來、車後是空的就沿原路倒退（043）；
    否則看 local costmap 上最近的致命格在車頭還是車尾那一側，往反方向移，那個方向掃過的矩形要是空的。
    探索原地轉完或中止的導航停在障礙物旁時，車後常沒有剛走過的軌跡，043 的條件從不成立
    （b46_s57 探索後第一個目標 19 s 規劃不出來、沒有觸發脫困，更新紀錄 048）。"""
    import numpy as np

    if came_from_behind and sweep_clear(points, xy, yaw, dist, -1):
        return -1
    if len(points) == 0:
        return 0
    d = np.asarray(points) - np.asarray(xy)
    k = int(np.argmin(np.hypot(d[:, 0], d[:, 1])))
    ahead = d[k, 0] * math.cos(yaw) + d[k, 1] * math.sin(yaw) > 0.0
    direction = -1 if ahead else 1
    return direction if sweep_clear(points, xy, yaw, dist, direction) else 0


def backoff_plan(points, xy, yaw: float, clear_m: float, max_dist: float = 0.25, step: float = 0.05,
                 min_gain: float = 0.03) -> tuple[int, float]:
    """重新錨定後離障礙物太近、原地轉會擦到時，先直線前進或倒退到哪裡（103：explore102b 停在離障礙物面 0.22 m，
    車角半徑 0.264 m，之後每次原地轉都擦到）。回傳 (方向 1 前進 / −1 倒退 / 0 不動, 距離 m)。
    選最短、掃過的矩形是空的、移完後離最近致命格 ≥ clear_m 的；都做不到就選讓距離變最大的（至少多 min_gain），否則不動。"""
    d0 = clearance_from(points, xy)
    if d0 >= clear_m:
        return 0, 0.0
    best, best_c = (0, 0.0), d0 + min_gain
    n = int(round(max_dist / step))
    for k in range(1, n + 1):
        dist = k * step
        for direction in (-1, 1):
            if not sweep_clear(points, xy, yaw, dist, direction):
                continue
            new = (xy[0] + direction * dist * math.cos(yaw), xy[1] + direction * dist * math.sin(yaw))
            c = clearance_from(points, new)
            if c >= clear_m:
                return direction, dist
            if c > best_c:
                best, best_c = (direction, dist), c
    return best


def rear_clear(points, xy, yaw: float, dist: float, body_back: float = 0.21, half_width: float = 0.19,
               margin: float = 0.03) -> bool:
    """往後退 dist 公尺時車尾掃過的矩形（車子座標 x ∈ [−body_back − dist − margin, 0]、|y| ≤ half_width）內沒有致命格。"""
    import math

    import numpy as np

    if len(points) == 0:
        return True
    c, s = math.cos(yaw), math.sin(yaw)
    d = points - np.asarray(xy)
    x, y = d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c
    inside = (x <= 0.0) & (x >= -(body_back + dist + margin)) & (np.abs(y) <= half_width)
    return not bool(inside.any())


class WedgeEscape:
    """導航目標執行中、車子 stuck_s 秒沒有移動（位置 < move_m、朝向 < turn_deg）時，沿剛開過來的路倒退 dist 公尺。

    車角卡在障礙物的 inscribed 區裡時，Nav2 的動作全部被碰撞檢查擋下：RPP 前進「collision ahead」，原地轉與倒退
    「Collision Ahead - Exiting」（b25–b35 的 BT 倒退 122 次有 106 次這樣中止；b35_s57 車角離障礙物角 0.06 m，卡 2 分鐘、3 個目標中止）。
    只在車子是從正後方開過來時才退：最近 trail_s 秒內這段 VIO 的位置裡，要有一點在車子座標 x ≤ −dist、|y| ≤ lateral_m
    （車子剛剛走過、確定是空的）。恢復期間的倒退（backup_m）預設關閉，因為那時 VIO 在發散、車後的判斷不可靠（b18c_s57）；
    這裡 VIO 正常，位置軌跡可信。VIO 重啟（odom 換了）時軌跡清空（更新紀錄 043）。"""

    def __init__(self, stuck_s: float = 10.0, move_m: float = 0.03, turn_deg: float = 5.0, dist: float = 0.15,
                 lateral_m: float = 0.08, min_interval_s: float = 20.0, trail_s: float = 60.0):
        self.stuck_s, self.move_m, self.turn = stuck_s, move_m, math.radians(turn_deg)
        self.dist, self.lateral_m, self.min_interval, self.trail_s = dist, lateral_m, min_interval_s, trail_s
        self.trail: deque[tuple[float, float, float]] = deque()
        self.ref = None   # (t, x, y, yaw)：上次移動的位姿
        self.pose = None
        self.last_escape = -math.inf

    def reset(self) -> None:
        self.trail.clear()
        self.ref = self.pose = None

    def on_pose(self, t: float, x: float, y: float, yaw: float) -> None:
        self.pose = (x, y, yaw)
        self.trail.append((t, x, y))
        while self.trail and t - self.trail[0][0] > self.trail_s:
            self.trail.popleft()
        if (self.ref is None or math.hypot(x - self.ref[1], y - self.ref[2]) > self.move_m
                or abs(math.atan2(math.sin(yaw - self.ref[3]), math.cos(yaw - self.ref[3]))) > self.turn):
            self.ref = (t, x, y, yaw)

    def came_from_behind(self) -> bool:
        if self.pose is None:
            return False
        x0, y0, yaw = self.pose
        c, s = math.cos(yaw), math.sin(yaw)
        for _, x, y in self.trail:
            dx, dy = x - x0, y - y0
            if dx * c + dy * s <= -self.dist and abs(-dx * s + dy * c) <= self.lateral_m:
                return True
        return False

    def should_escape(self, t: float, goal_active: bool) -> bool:
        """方向由 escape_direction 決定（不再只限從正後方開過來）。"""
        return (goal_active and self.ref is not None and t - self.ref[0] >= self.stuck_s
                and t - self.last_escape >= self.min_interval)

    def escaped(self, t: float) -> None:
        self.last_escape = t
        self.ref = None


class StationaryTracker:
    """依實際送出的速度指令判斷車子是否確定靜止：指令歸零後已持續 settle_s 秒（等車子減速停下）。
    還沒送過任何非 0 指令時視為靜止（車子沒被命令動過）。"""

    def __init__(self, settle_s: float = 0.5, eps: float = 1e-3):
        self.settle_s, self.eps = settle_s, eps
        self.moving = False
        self.zero_since = None     # 指令從非 0 變成 0 的時刻；None 表示從沒動過

    def on_command(self, t: float, linear: float, angular: float) -> None:
        moving = abs(linear) > self.eps or abs(angular) > self.eps
        if self.moving and not moving:
            self.zero_since = t
        self.moving = moving

    def stationary(self, t: float) -> bool:
        if self.moving:
            return False
        return self.zero_since is None or t - self.zero_since >= self.settle_s


class RotatingTracker:
    """依送出的指令判斷車子是否在原地轉：線速度指令歸零已持續 settle_s 秒（等車子停止前進），角速度指令 > min_rate。"""

    def __init__(self, settle_s: float = 0.5, min_rate: float = 0.05, eps: float = 1e-3):
        self.settle_s, self.min_rate, self.eps = settle_s, min_rate, eps
        self.linear_zero_since: float | None = None
        self.angular = 0.0

    def on_command(self, t: float, linear: float, angular: float) -> None:
        if abs(linear) > self.eps:
            self.linear_zero_since = None
        elif self.linear_zero_since is None:
            self.linear_zero_since = t
        self.angular = angular

    def rotating(self, t: float) -> bool:
        return (abs(self.angular) > self.min_rate and self.linear_zero_since is not None
                and t - self.linear_zero_since >= self.settle_s)


class StillDriftLatch:
    """正常導航中：車子確定靜止、VIO 卻估出速度 > speed 時鎖定為 True，直到車子再動。
    鎖定後 ZUPT 會把 VIO 速度拉回 0，所以不能每次都重新比較速度。"""

    def __init__(self, speed: float = 0.03):
        self.speed = speed
        self.on = False

    def update(self, stationary: bool, vio_speed: float) -> bool:
        if not stationary:
            self.on = False
        elif vio_speed > self.speed:
            self.on = True
        return self.on


class RecoveryDrift:
    """恢復期間新 VIO 的 base 位置離它第一筆位姿多遠。恢復時車子只停著或原地轉，base 位置應該不變；
    新的 VIO 在原地轉時估出位移，relocalizer 會用漂移前後的視角解出錯的錨點，錨定後幾秒又失效
    （b25_s57：轉了 40 s 漂 1.0 m，錨點差 0.4 m，錨定後 2.9 s 又失效；b25_s77：漂 0.56 m，1.5 s 後又失效，更新紀錄 028）。
    新的 VIO 從位姿時間戳中斷超過 min_gap_s 後的第一筆算起：舊的 OpenVINS 被結束前最多還會送 3 s，不能當起點。"""

    def __init__(self, min_gap_s: float = 1.0):
        self.min_gap_s = min_gap_s
        self.last_stamp: float | None = None
        self.origin: tuple[float, float] | None = None

    def reset(self) -> None:
        self.origin = None

    def update(self, stamp: float, xy: tuple[float, float], recovering: bool) -> float:
        """回傳 base 離新 VIO 第一筆位姿的距離；不在恢復中或新的 VIO 還沒出來時為 0。"""
        new_session = self.last_stamp is not None and stamp - self.last_stamp > self.min_gap_s
        self.last_stamp = stamp
        if not recovering:
            self.origin = None
            return 0.0
        if new_session:
            self.origin = xy
        return 0.0 if self.origin is None else math.hypot(xy[0] - self.origin[0], xy[1] - self.origin[1])


def kill_matching(match: str, sig: int = signal.SIGTERM) -> list[int]:
    """結束命令列含 run_subscribe_msckf 與 match 的程序。
    不用 pkill -f：本節點的參數也含同一個設定檔路徑，會把自己一起殺掉。"""
    killed = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) == os.getpid():
            continue
        try:
            cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if "run_subscribe_msckf" in cmd and match in cmd and "vio_guard" not in cmd:
            try:
                os.kill(int(d.name), sig)
                killed.append(int(d.name))
            except OSError:
                pass
    return killed


def still_alive(pids: list[int]) -> list[int]:
    alive = []
    for pid in pids:
        try:
            os.kill(pid, 0)
            alive.append(pid)
        except OSError:
            pass
    return alive


class VioGuard(Node):
    def __init__(self) -> None:
        super().__init__("vio_guard")
        self.declare_parameter("window_s", 1.5)
        self.declare_parameter("margin_mps", 0.15)
        self.declare_parameter("stale_s", 1.0)
        # 145：感測器輸入的 topic（逗號分隔，實車由 run_real.sh 給；空字串 = 不判斷，模擬照舊）
        self.declare_parameter("input_topics", "")
        self.declare_parameter("openvins_match", "")   # pkill -f 用的字串（例如這次的 estimator_config 路徑）
        self.declare_parameter("startup_grace_s", 20.0)
        self.declare_parameter("mismatch_grace_s", 3.0)   # 「VIO 比指令快」在 VIO 第一筆後這麼久就開始偵測（detection_active）
        self.declare_parameter("startup_gap_m", 0.5)      # 起步時 VIO 位移和指令積分差這麼多就判定失效（CommandDeadReckoning）
        self.declare_parameter("stationary_settle_s", 0.5)   # 指令歸零後多久才算確定靜止（車子減速時間）
        self.declare_parameter("rotating_hint", True)         # 原地轉時發布 /ov_msckf/rotating_hint（RotatingTracker）
        self.declare_parameter("still_drift_mps", 0.03)       # 正常導航中靜止時 VIO 速度超過這個值就啟用靜止提示
        self.declare_parameter("recover_timeout_s", 120.0)   # 恢復期間這麼久沒重新錨定，就再重啟一次 OpenVINS（要夠掃描一圈）
        # 掃描節奏（更新紀錄 052）：VIO 回來到錨定的中位數 24 s，大多在等轉到 45° 的方向差（8 s + 兩步 × 5.3 s）；
        # 靜止初始化只要 1.5 s，等待從 8 s 降到 4 s、每步停 4 s 降到 2.5 s（重新定位改成每 0.5 s 一次，每步仍有好幾個視角）
        self.declare_parameter("scan_after_s", 4.0)
        self.declare_parameter("scan_turn_s", 1.3)
        self.declare_parameter("scan_rate", 0.4)            # rad/s；每次約 30°
        self.declare_parameter("scan_pause_s", 2.5)
        self.declare_parameter("scan_steps", 12)
        self.declare_parameter("blind_scan_after_s", 15.0)   # 重啟後這麼久 VIO 還沒輸出就直接掃描
        self.declare_parameter("boot_scan_pause_s", 6.0)   # 113：開機盲掃每步停的秒數
        self.declare_parameter("boot_no_vio_s", 20.0)   # 113：載入地圖包開機這麼久還沒有 VIO 位姿（畫面沒紋理、初始化不了）就處理
        # 恢復時怎麼動（090）：scan = 自動原地掃描（模擬，預設）；manual = 不自動動，VIO 回來 manual_release_s 後才轉發遙控指令
        # （限速 manual_max_v / manual_max_w），由人慢慢開去重新錨定。實車原地轉時 OpenVINS 初始化不了（12-08 兩次叫停）
        self.declare_parameter("recovery_motion", "scan")
        self.declare_parameter("manual_release_s", 2.0)
        self.declare_parameter("manual_max_v", 0.12)
        self.declare_parameter("manual_max_w", 0.5)
        # 遙控指令的 topic（094）：manual 恢復時只轉發這裡的指令。Nav2 也發 /cmd_vel_safe，12-08 full093 恢復中被當成遙控、
        # 用錯的定位開了約 100 s 撞到東西；平常兩邊都轉發
        self.declare_parameter("teleop_topic", "/cmd_vel_teleop")
        self.declare_parameter("start_unanchored", False)   # 099：載入地圖包開機，VIO 起來後先走一次恢復來錨定
        # 原地掃描前要求車身旋轉半徑（矩形半對角線 0.27 m）+ 餘量內沒有障礙物。掃描指令直接發 /cmd_vel、不經過
        # collision monitor：b16/b17 換場景的接觸樣本大多（215/329、625/670、100/100）發生在恢復期間（更新紀錄 024）
        self.declare_parameter("scan_clearance_m", 0.32)
        self.declare_parameter("escalate_noscan_after", 1)   # 不能掃描的恢復連續幾次沒錨定後改用慢速掃描（chained_scan_decision）
        # 不能掃描（旁邊有障礙物）時，VIO 回來這麼久還沒錨定就在同一次恢復裡改用慢速掃描，不等 recover_timeout_s 重啟 OpenVINS。
        # 只有一個視角時方向差到不了、ORB 常對不上：interactive3_s33、b51_s33 都等滿 120 s 才重啟改慢速掃描，之後 13–17 s 就錨定
        self.declare_parameter("noscan_escalate_s", 20.0)
        # 恢復期間新的 VIO 位置漂超過這個值（車子只停著或原地轉）就再重啟（RecoveryDrift）。
        # b22、b25 其他的恢復最多漂 0.26 m；錨定錯、錨定後 3 s 內又失效的 2 次是 0.56、1.01 m（更新紀錄 028）
        self.declare_parameter("recover_drift_m", 0.3)
        # 太靠近障礙物不能掃描時先倒退這麼遠（車尾那一側在失效當下的 local costmap 上要是空的），再看能不能掃描。
        # 只停著不掃描的話，正對近距離障礙物時 OpenVINS 常常初始化不了（b18b_s3：離障礙物 0.23 m，連續 6 次重啟）
        # 預設關閉：b18c_s57 倒退時撞到車後的障礙物（local costmap 不記錄未知區、VIO 發散時朝向也可能不準，判斷不可靠）
        self.declare_parameter("backup_m", 0.0)
        # 導航中卡在障礙物旁（目標執行中、這麼久沒移動）就沿剛開過來的路倒退 wedge_backup_m（WedgeEscape）；0 關閉
        self.declare_parameter("wedge_stuck_s", 10.0)
        self.declare_parameter("wedge_backup_m", 0.15)
        # 重新錨定後離最近致命格 < scan_clearance_m（原地轉會擦到）就先直線移開，最多這麼遠（backoff_plan，103）；0 關閉
        self.declare_parameter("anchor_backoff_m", 0.25)
        self.declare_parameter("anchor_backoff_clear_m", -1.0, ParameterDescriptor(dynamic_typing=True))   # 移開的門檻；< 0 用 scan_clearance_m
        # 卡住判斷（StallCheck，123）：另一個速度來源的 topic（Odometry，twist.linear.x）；空字串 = 關閉（模擬預設）。
        # 實車 run_real 在 FLOOR=1（地板里程）或有編碼器時給 /wheel/odom。判定卡住時停車 stall_hold_s 秒、不重啟 OpenVINS
        self.declare_parameter("stall_topic", "")
        self.declare_parameter("stall_hold_s", 2.0)
        self.declare_parameter("stall_still_mps", 0.02)
        # 測試用：導航開始後幾秒強制觸發一次失效。允許整數或浮點數（命令列傳 40 會被當成整數）
        self.declare_parameter("test_fault_after_nav_s", -1.0, ParameterDescriptor(dynamic_typing=True))
        # 測試用（104）：導航開始後，local costmap 上車子中心離最近致命格 < 這個距離時強制觸發一次失效（測錨定後先移開）
        self.declare_parameter("test_fault_near_m", -1.0, ParameterDescriptor(dynamic_typing=True))
        # 測試用：節點啟動（建圖圈開始）後幾秒強制觸發一次失效，測建圖圈中的恢復
        self.declare_parameter("test_fault_after_start_s", -1.0, ParameterDescriptor(dynamic_typing=True))
        g = lambda n: self.get_parameter(n).value
        self.detector = SpeedMismatchDetector(g("window_s"), g("margin_mps"))
        self.slow_detector = SlowVioDetector()
        self.stale_s, self.match, self.grace = g("stale_s"), g("openvins_match"), g("startup_grace_s")
        self.mismatch_grace = g("mismatch_grace_s")
        self.first_vio = None   # 第一筆 VIO 位姿的時間（detection_active）
        self.start_unanchored = bool(g("start_unanchored"))
        self.boot_pending = False   # 開機定位中（100）：還沒錨定過，不套 recover_timeout_s（沒錨定是因為還沒開到看得到的地方，不是 VIO 壞了）
        self.startup_gap_m = g("startup_gap_m")
        self.dead_reckoning = CommandDeadReckoning()
        self.startup_gap = 0.0   # 起步時偵測到的位移差（> startup_gap_m 時下一個 tick 判定失效）
        self.recover_timeout = g("recover_timeout_s")
        self.scan = (g("scan_after_s"), g("scan_turn_s"), g("scan_pause_s"), int(g("scan_steps")), g("scan_rate"))
        self.blind_scan_after = g("blind_scan_after_s")
        self.boot_no_vio = g("boot_no_vio_s")
        self.boot_scan_pause = g("boot_scan_pause_s")
        self.boot_no_vio_warned = False
        self.recovery_motion = g("recovery_motion")
        if self.recovery_motion not in ("scan", "manual"):
            raise ValueError(f"recovery_motion 要是 scan 或 manual：{self.recovery_motion}")
        self.manual = (g("manual_release_s"), g("manual_max_v"), g("manual_max_w"))
        self.op_cmd: tuple[float, float, float] | None = None   # manual 恢復時最後一筆遙控指令 (時間, v, w)
        self.manual_logged = False
        self.scan_clearance = g("scan_clearance_m")
        self.backup_m = g("backup_m")
        self.backup_window = None   # (開始, 結束) 時間；None 表示不倒退
        self.wedge = WedgeEscape(stuck_s=g("wedge_stuck_s"), dist=g("wedge_backup_m"))
        self.escape_dir = -1
        self.wedge_on = g("wedge_stuck_s") > 0 and g("wedge_backup_m") > 0
        self.escape_until = None   # 正在倒退脫困時：結束時間
        self.anchor_backoff_m = g("anchor_backoff_m")
        self.anchor_backoff_clear = float(g("anchor_backoff_clear_m"))
        if self.anchor_backoff_clear < 0:
            self.anchor_backoff_clear = g("scan_clearance_m")
        self.backoff_pending = False   # 剛重新錨定、還沒檢查要不要先移開（103）
        self.backoffs = 0
        self.escapes = 0
        self.stall = StallCheck(still_mps=g("stall_still_mps")) if g("stall_topic") else None
        self.stall_hold = g("stall_hold_s")
        self.stall_until = None   # 判定卡住後停車到這個時間（不轉發 Nav2 / 遙控的指令）
        self.stalls = 0
        if self.stall is not None:
            self.create_subscription(Odometry, g("stall_topic"),
                                     lambda m: self.stall.add(self.now(), m.twist.twist.linear.x), 50)
        self.goal_active = False
        self.create_subscription(GoalStatusArray, "/navigate_to_pose/_action/status", self.on_goal_status, 10)
        self.last_pose_xyyaw = None
        self.local_costmap = None
        self.scan_allowed = True
        self.scan_slow = False
        self.chain_scan_allowed = True   # 這串恢復第一次失效時的掃描判斷（連續重啟時沿用）
        self.chain_noscan = 0
        self.escalate_after = int(g("escalate_noscan_after"))
        self.noscan_escalate_s = g("noscan_escalate_s")
        self.escalated_t = None
        self.recover_drift_m = g("recover_drift_m")
        self.recov_drift = RecoveryDrift()
        self.drifted = 0.0   # 恢復期間偵測到的新 VIO 漂移（> 0 時下一個 tick 重啟）
        self.create_subscription(OccupancyGrid, "/local_costmap/costmap", lambda m: setattr(self, "local_costmap", m), 1)
        self.vio_back = None   # 恢復期間新的 VIO 第一次輸出的時間
        self.blind_logged = False
        self.recover_started = None
        self.test_fault_after = float(g("test_fault_after_nav_s"))
        self.test_fault_near = float(g("test_fault_near_m"))
        self.test_fault_start = float(g("test_fault_after_start_s"))
        self.nav_started = None
        self.state = "ok"
        self.last_vio = None
        self.started = None
        self.faults = 0
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.stationary = StationaryTracker(g("stationary_settle_s"))
        self.rotating = RotatingTracker(g("stationary_settle_s"))
        self.rotating_hint = bool(g("rotating_hint"))
        self.rot_pub = self.create_publisher(Bool, "/ov_msckf/rotating_hint", 10)
        self.drift_latch = StillDriftLatch(g("still_drift_mps"))
        self.vio_speed = 0.0
        self.drift_hints = 0
        self.hint_pub = self.create_publisher(Bool, "/ov_msckf/stationary_hint", 10)
        # 牆鐘計時：模擬比即時慢時，模擬時間的計時器會讓提示間隔超過 OpenVINS 的 0.3 s 有效期
        self.create_timer(0.05, self.publish_hint, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.reset_pub = self.create_publisher(Empty, "/vio_guard/reset", 10)
        # 狀態用 transient local：晚訂閱的節點（例如目標執行器）也能拿到最新狀態
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.state_pub = self.create_publisher(String, "/vio_guard/state", latched)
        self.create_subscription(Twist, "/cmd_vel_safe", self.on_cmd, 10)
        self.create_subscription(Twist, g("teleop_topic"), self.on_teleop, 10)
        self.create_subscription(Odometry, "/slam/odom", self.on_odom, 20)
        self.input_hold, self.holding = InputHold(self.stale_s), False
        types = {"/imu/data": Imu, "/camera/camera_info": CameraInfo}
        for topic in filter(None, g("input_topics").split(",")):
            # raw=True：只要到達時間，不反序列化（IMU 200 Hz）
            self.create_subscription(types[topic], topic, lambda _m, n=topic: self.input_hold.add(n, self.now()),
                                     qos_profile_sensor_data, raw=True)
        self.create_subscription(Bool, "/slam/anchored", self.on_anchored, 10)
        self.create_subscription(Empty, "/vio_guard/nav_started", lambda _m: setattr(self, "nav_started", self.now()), 10)
        # 重新錨定後清掉 costmap：恢復期間累積的障礙物位置是錯的
        self.clear_clients = [self.create_client(ClearEntireCostmap, f"/{c}/clear_entirely_{c}")
                              for c in ("global_costmap", "local_costmap")]
        self.create_timer(0.1, self.tick)

    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def on_odom(self, msg: Odometry) -> None:
        t = self.now()
        self.last_vio = t
        if self.first_vio is None:
            self.first_vio = t
        # 剛判定失效時舊的 OpenVINS 可能還送出最後幾筆，2 秒後的才算新的 VIO
        if self.state == "recovering" and self.vio_back is None and t - self.recover_started > 2.0:
            self.vio_back = t
        v = msg.twist.twist.linear
        self.vio_speed = (v.x ** 2 + v.y ** 2) ** 0.5
        p = msg.pose.pose.position
        new_session = self.state == "recovering" and self.recov_drift.origin is None
        d = self.recov_drift.update(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, (p.x, p.y),
                                    self.state == "recovering")
        if new_session and self.recov_drift.origin is not None and len(self.clear_clients) > 1 and self.clear_clients[1].service_is_ready():
            # 新的 VIO 第一筆位姿：odom 換了，local costmap 裡舊 odom 的標記錯位，在這裡清；之後恢復掃描看到的會留下來，
            # 錨定時不再清 local costmap（b27_s57 清掉 2 s 後就擦到看不到的內部障礙物，更新紀錄 039）
            self.clear_clients[1].call_async(ClearEntireCostmap.Request())
        if d > self.recover_drift_m + (self.backup_m if self.backup_window is not None else 0.0):
            self.drifted = max(self.drifted, d)
        if self.state == "ok":
            q = msg.pose.pose.orientation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))
            self.last_pose_xyyaw = (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw)
        if self.state == "ok":
            self.detector.add_vio(t, (v.x ** 2 + v.y ** 2) ** 0.5)
            self.slow_detector.add_vio(t, (v.x ** 2 + v.y ** 2) ** 0.5)
            if self.last_pose_xyyaw is not None:
                self.wedge.on_pose(t, *self.last_pose_xyyaw)
        # 起步的位移檢查：只在「速度不符已開、其他偵測還沒開」的這段時間（detection_active）
        mismatch_on, others_on = detection_active(t, self.started if self.started is not None else t, self.first_vio,
                                                  self.grace, self.mismatch_grace)
        if self.state == "ok" and mismatch_on and not others_on:
            q = msg.pose.pose.orientation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))
            gap = self.dead_reckoning.on_pose(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, (p.x, p.y), yaw)
            if gap > self.startup_gap_m:
                self.startup_gap = gap
        else:
            self.dead_reckoning.reset()

    def send(self, msg: Twist) -> None:
        self.stationary.on_command(self.now(), msg.linear.x, msg.angular.z)
        self.rotating.on_command(self.now(), msg.linear.x, msg.angular.z)
        if self.stationary.moving:
            self.hint_pub.publish(Bool(data=False))   # 要動了：立刻撤銷，不等下一次計時器
        self.pub.publish(msg)

    def publish_hint(self) -> None:
        if self.now() > 0:
            still = self.stationary.stationary(self.now())
            was = self.drift_latch.on
            # 車子動過之後才用：開頭靜止時 VIO 剛初始化，強制 ZUPT 會讓起步時沒有視覺約束（demo_interior8、11）
            drift = (self.state == "ok" and self.stationary.zero_since is not None
                     and self.drift_latch.update(still, self.vio_speed))
            if drift and not was:
                self.drift_hints += 1
                self.get_logger().warn(f"車子靜止但 VIO 估計速度 {self.vio_speed:.2f} m/s，啟用靜止提示（第 {self.drift_hints} 次）")
            self.hint_pub.publish(Bool(data=still and (self.state == "recovering" or drift)))
            if self.rotating_hint:
                self.rot_pub.publish(Bool(data=self.rotating.rotating(self.now())))

    def on_goal_status(self, msg: GoalStatusArray) -> None:
        active = any(s.status == GoalStatus.STATUS_EXECUTING for s in msg.status_list)
        if active and not self.goal_active:
            # 目標剛開始：「多久沒移動」從現在算。互動模式車子停著等使用者指定目標，目標一送出就被當成卡住、往前衝 0.15 m
            # （interactive3_s33，更新紀錄 052）
            self.wedge.ref = None
        self.goal_active = active

    def on_teleop(self, msg: Twist) -> None:
        """遙控指令：manual 恢復時存起來（由 tick 限速轉發），其他時候和 Nav2 的指令一樣處理。"""
        if self.state == "recovering" and self.recovery_motion == "manual":
            self.op_cmd = (self.now(), msg.linear.x, msg.angular.z)
            return
        self.forward(msg)

    def on_cmd(self, msg: Twist) -> None:
        if self.state == "recovering" and self.recovery_motion == "manual":
            return   # Nav2 的指令：恢復中定位不可信，不轉發（094）
        self.forward(msg)

    def forward(self, msg: Twist) -> None:
        if self.state != "ok" or self.escape_until is not None or self.holding:
            return   # 恢復期間的指令由 tick 發出（停車或掃描）；倒退脫困時也不轉發 Nav2 的指令
        if self.stall_until is not None and self.now() < self.stall_until:
            return   # 判定卡住、停車中（123）
        self.detector.add_cmd(self.now(), abs(msg.linear.x))
        self.slow_detector.add_cmd(self.now(), abs(msg.linear.x))
        self.dead_reckoning.on_command(msg.linear.x)
        self.send(msg)

    def on_anchored(self, msg: Bool) -> None:
        if msg.data:
            self.boot_pending = False
        if msg.data and self.state == "recovering":
            self.state = "ok"
            self.detector.reset()
            self.slow_detector.reset()
            # 只清 global costmap（map 座標，錨定前的標記錯位）；local costmap 在 odom 座標，恢復掃描的觀測仍然對（更新紀錄 039）
            if self.clear_clients[0].service_is_ready():
                self.clear_clients[0].call_async(ClearEntireCostmap.Request())
            self.get_logger().info("已重新錨定，清除 global costmap，恢復導航")
            self.backoff_pending = self.anchor_backoff_m > 0
            self.last_pose_xyyaw = None   # 等錨定後新的 VIO 位姿（和 local costmap 同一個 odom）

    def tick(self) -> None:
        t = self.now()
        if t <= 0:
            return
        if self.started is None:
            self.started = t
        self.state_pub.publish(String(data=self.state))
        if self.state == "recovering" and not self.boot_pending and t - self.recover_started > self.recover_timeout:
            self.trigger(f"{self.recover_timeout:.0f} 秒內沒有重新錨定")
            return
        if self.state == "recovering" and self.recovery_motion == "manual":
            # 人會開車去找錨點，不做「恢復中沒平移卻漂了」的檢查、不倒退、不掃描
            release_s, max_v, max_w = self.manual
            v, w = manual_recovery_command(t, self.vio_back, release_s, self.op_cmd, 0.5, max_v, max_w)
            if self.vio_back is not None and t - self.vio_back >= release_s and not self.manual_logged:
                self.manual_logged = True
                self.get_logger().warn(f"VIO 已回來：恢復遙控（限速 {max_v:.2f} m/s、{max_w:.1f} rad/s），請慢慢開回走過的地方讓它重新錨定")
            cmd = Twist()
            cmd.linear.x, cmd.angular.z = v, w
            self.send(cmd)
            return
        if self.state == "recovering" and self.drifted > 0.0:
            self.trigger(f"恢復中車子沒有平移，新的 VIO 位置卻漂了 {self.drifted:.2f} m")
            return
        if self.state == "recovering":
            cmd = Twist()
            scan_t0 = self.recover_started
            if self.backup_window is not None:
                b0, b1 = self.backup_window
                if b0 <= t < b1:
                    cmd.linear.x = -self.backup_m / (b1 - b0)
                scan_t0 = b1   # 倒退完才開始掃描的時間軸
            if (not self.scan_allowed and self.vio_back is not None and self.noscan_escalate_s > 0
                    and t - self.vio_back > self.noscan_escalate_s):
                self.scan_allowed, self.scan_slow, self.escalated_t = True, True, t
                self.get_logger().warn(f"不能掃描的恢復 VIO 回來 {self.noscan_escalate_s:.0f} 秒還沒錨定：改用慢速原地掃描")
            if self.escalated_t is not None:
                scan_t0 = max(scan_t0, self.escalated_t - self.scan[0])   # 改成掃描的當下就開始轉
            if self.scan_allowed and t >= scan_t0:
                vio_back = None if self.vio_back is None else max(self.vio_back, scan_t0)
                scan = self.scan
                if self.boot_pending and self.vio_back is None:
                    # 113：開機盲掃（VIO 從沒起來過）每步停久一點讓靜止初始化有完整的靜止窗，最多 11 步不轉回原本沒紋理的方向
                    # （rs9_flowB2：停 2.5 s、12 步 × 30° 剛好轉回原方向，600 s 都沒初始化）
                    after_s, turn_s, pause_s, steps, rate = scan
                    scan = (after_s, turn_s, max(pause_s, self.boot_scan_pause), min(steps, 11), rate)
                if self.scan_slow:   # 每步角度不變、轉速減半
                    after_s, turn_s, pause_s, steps, rate = scan
                    scan = (after_s, 2 * turn_s, pause_s, steps, rate / 2)
                cmd.angular.z = recovery_turn(t, scan_t0, vio_back, self.blind_scan_after, scan)
            if self.vio_back is None and cmd.angular.z != 0.0 and not self.blind_logged:
                self.blind_logged = True
                self.get_logger().warn(f"重啟 {self.blind_scan_after:.0f} 秒後還沒有 VIO 位姿：直接原地掃描找有紋理的方向")
            self.send(cmd)
            return
        if self.state != "ok":
            self.holding = False
            return
        holding = self.input_hold.update(t)
        if holding != self.holding:
            self.holding = holding
            self.detector.reset()
            self.slow_detector.reset()
            self.wedge.reset()
            self.get_logger().warn("感測器資料停住（多半是無線網路）：停車等待，不重啟 VIO" if holding else "停車等資料結束：恢復正常判斷")
        if holding:
            self.send(Twist())
            return
        # 建圖圈的強制失效不受起步寬限期（startup_grace_s）限制：要能重現出發後 1 m 內就失效、回滾後只剩起點關鍵幀的情況
        # （088；≥ 寬限期的設定和之前一樣）
        if (self.start_unanchored and self.first_vio is None and self.boot_no_vio > 0
                and t - self.started >= self.boot_no_vio and not self.boot_no_vio_warned):
            # 113：rs9_flowB 出發點正對沒有紋理的障礙物面，OpenVINS 一直抓不到特徵點、不初始化（不會印任何訊息），
            # 開機定位等不到 VIO 就永遠不觸發。模擬 scan：直接進開機恢復，blind_scan_after_s 後原地一步步轉（每步停下讓它靜止初始化）；
            # 實車 manual：恢復中 VIO 沒回來會鎖住遙控，所以不觸發，只提示人把車轉向有東西的方向
            self.boot_no_vio_warned = True
            if self.recovery_motion == "manual":
                self.get_logger().warn(f"開機 {self.boot_no_vio:.0f} 秒還沒有 VIO 位姿：畫面可能沒有紋理，請把車慢慢轉向有東西的方向後停住")
            else:
                self.start_unanchored = False
                self.trigger(f"載入地圖包：開機 {self.boot_no_vio:.0f} 秒沒有 VIO 位姿，原地掃描找有紋理的方向", restart=False)
            return
        if self.start_unanchored and self.first_vio is not None and t - self.first_vio >= 2.0:
            # 載入地圖包開機（099）：VIO 起來 2 s 後走一次恢復（relocalizer 全域重新定位；100 起不重啟 OpenVINS），
            # 錨定前車子不接受導航指令；實車 manual 由人慢慢開、模擬 scan 原地掃描
            self.start_unanchored = False
            self.trigger("載入地圖包：開機定位", restart=False)
            return
        if self.test_fault_start >= 0 and t - self.started >= self.test_fault_start:
            self.test_fault_start = -1.0
            self.trigger("測試用強制失效（建圖圈）")
            return
        mismatch_on, others_on = detection_active(t, self.started, self.first_vio, self.grace, self.mismatch_grace)
        if not others_on:
            if mismatch_on and self.detector.faulty():
                self.trigger("VIO 速度與指令不符（建圖圈起步）")
            elif mismatch_on and self.startup_gap > 0.0:
                self.trigger(f"VIO 的位移和指令積分差 {self.startup_gap:.2f} m（建圖圈起步）")
            return
        if (self.test_fault_after >= 0 and self.nav_started is not None
                and t - self.nav_started >= self.test_fault_after):
            self.test_fault_after = -1.0
            self.trigger("測試用強制失效")
            return
        if self.test_fault_near > 0 and self.nav_started is not None and self.local_costmap is not None:
            cm = self.local_costmap
            d = nearest_lethal_m(cm.data, cm.info.width, cm.info.height, cm.info.resolution)
            if d < self.test_fault_near:
                self.test_fault_near = -1.0
                self.trigger(f"測試用強制失效（離障礙物 {d:.2f} m）")
                return
        stale = self.last_vio is not None and t - self.last_vio > self.stale_s
        if stale or self.detector.faulty():
            self.trigger("VIO 輸出中斷" if stale else "VIO 速度與指令不符")
        elif self.stall_until is not None and t < self.stall_until:
            self.send(Twist())   # 卡住停車中（123）
        elif self.slow_detector.faulty():
            if self.stall is not None and self.stall.stalled(t):
                # 另一個速度來源也說沒動：車子真的卡住（馬達推不動、輪子卡到），VIO 沒錯，不重啟 OpenVINS（123）
                self.stalls += 1
                self.stall_until = t + self.stall_hold
                self.slow_detector.reset()
                self.detector.reset()
                self.send(Twist())
                self.get_logger().warn(f"指令在走、VIO 和 {self.get_parameter('stall_topic').value} 都說車子沒動：判定卡住"
                                       f"（第 {self.stalls} 次），停車 {self.stall_hold:.0f} 秒、不重啟 VIO；"
                                       "一直發生時檢查馬達電源、輪子有沒有卡到")
            else:
                self.trigger("VIO 估的車速遠低於指令（尺度塌縮）")
        elif self.backoff_pending and self.last_pose_xyyaw is not None and self.local_costmap is not None:
            self.backoff_pending = False
            cm, (x, y, yaw) = self.local_costmap, self.last_pose_xyyaw
            pts = lethal_points(cm.data, cm.info.width, cm.info.height, cm.info.resolution,
                                (cm.info.origin.position.x, cm.info.origin.position.y))
            direction, dist = backoff_plan(pts, (x, y), yaw, self.anchor_backoff_clear, self.anchor_backoff_m)
            if direction != 0:
                self.backoffs += 1
                self.escape_dir, self.escape_until = direction, t + dist / 0.05
                self.get_logger().warn(f"重新錨定後離障礙物 {clearance_from(pts, (x, y)):.2f} m，原地轉會擦到：先"
                                       f"{'倒退' if direction < 0 else '前進'} {dist:.2f} m 再恢復導航（第 {self.backoffs} 次）")
        elif self.escape_until is not None:
            if t < self.escape_until:
                cmd = Twist()
                cmd.linear.x = 0.05 * self.escape_dir
                self.detector.add_cmd(t, 0.05)
                self.slow_detector.add_cmd(t, 0.05)
                self.send(cmd)
            else:
                self.escape_until = None
                self.wedge.escaped(t)
                self.send(Twist())
        elif self.wedge_on and self.wedge.should_escape(t, self.goal_active):
            cm, (x, y, yaw) = self.local_costmap, self.wedge.pose
            pts = (lethal_points(cm.data, cm.info.width, cm.info.height, cm.info.resolution,
                                 (cm.info.origin.position.x, cm.info.origin.position.y)) if cm is not None else [])
            self.escape_dir = escape_direction(pts, (x, y), yaw, self.wedge.dist, self.wedge.came_from_behind())
            if self.escape_dir != 0:
                self.escapes += 1
                self.escape_until = t + self.wedge.dist / 0.05
                self.get_logger().warn(f"導航中 {self.wedge.stuck_s:.0f} 秒沒有移動：{'倒退' if self.escape_dir < 0 else '前進'} "
                                       f"{self.wedge.dist:.2f} m 脫困（第 {self.escapes} 次）")
            else:
                self.wedge.escaped(t)   # 前後都有障礙物：這次不動，min_interval 後再看

    def trigger(self, reason: str, restart: bool = True) -> None:
        """restart=False：開機定位（100）。VIO 是剛啟動的、沒有壞，不重啟 OpenVINS，只停 Nav2、讓 relocalizer 開始全域重新定位，
        VIO 一直在，馬上可以限速遙控。099 會重啟：full093 重播時車子（錄影）一直在動，新的 OpenVINS 235 s 才初始化。"""
        self.boot_pending = not restart
        self.faults += 1
        chained = self.state == "recovering"
        self.state = "recovering"
        self.recover_started = self.now()
        self.vio_back = None
        self.blind_logged = False
        self.op_cmd = None
        self.manual_logged = False
        if self.recovery_motion == "manual" and restart:
            self.get_logger().warn("recovery_motion=manual：停車等 VIO 重新初始化，期間不接受遙控、請不要碰車")
        self.drift_latch.on = False
        self.escape_until = None
        self.stall_until = None
        self.wedge.reset()
        self.recov_drift.reset()
        self.drifted = 0.0
        self.startup_gap = 0.0
        self.dead_reckoning.reset()
        # 失效當下的 local costmap（之後 VIO 重啟、odom 換了，但車子停著，障礙物相對車子的位置不變）
        cm = self.local_costmap
        self.backup_window = None
        self.scan_allowed = True
        self.scan_slow = False
        self.escalated_t = None
        if chained:
            self.scan_allowed, self.scan_slow, self.chain_noscan = chained_scan_decision(
                self.chain_scan_allowed, self.chain_noscan, self.escalate_after)
            if self.scan_slow and self.recovery_motion != "manual":   # manual 不會掃描，別誤導（094）
                self.get_logger().warn(f"不能掃描的恢復已經連續 {self.chain_noscan} 次沒有錨定：這次改用慢速原地掃描")
            elif not self.scan_allowed:
                self.get_logger().warn("連續重啟：車子沒有移動，沿用這串恢復第一次的判斷，不做原地掃描")
        elif cm is not None and self.last_pose_xyyaw is not None:
            pts = lethal_points(cm.data, cm.info.width, cm.info.height, cm.info.resolution,
                                (cm.info.origin.position.x, cm.info.origin.position.y))
            x, y, yaw = self.last_pose_xyyaw
            d = clearance_from(pts, (x, y))
            if d <= self.scan_clearance and self.backup_m <= 0:
                self.scan_allowed = False
                self.get_logger().warn(f"車子旁邊 {d:.2f} m 有障礙物，這次恢復不做原地掃描")
            elif d <= self.scan_clearance:
                back_xy = (x - self.backup_m * math.cos(yaw), y - self.backup_m * math.sin(yaw))
                d_back = clearance_from(pts, back_xy)
                if rear_clear(pts, (x, y), yaw, self.backup_m) and d_back > self.scan_clearance:
                    t0 = self.recover_started + 1.0
                    self.backup_window = (t0, t0 + self.backup_m / 0.05)   # 0.05 m/s
                    self.get_logger().warn(f"車子旁邊 {d:.2f} m 有障礙物：先倒退 {self.backup_m:.2f} m（之後 {d_back:.2f} m）再掃描")
                else:
                    self.scan_allowed = False
                    self.get_logger().warn(f"車子旁邊 {d:.2f} m 有障礙物、後方也不夠空，這次恢復不做原地掃描")
        if not chained:
            self.chain_scan_allowed, self.chain_noscan = self.scan_allowed, 0
        self.state_pub.publish(String(data=self.state))   # 立刻通知，不等下一個 tick
        self.send(Twist())
        self.reset_pub.publish(Empty())
        if not restart:
            self.get_logger().warn(f"{reason}：停車、等 relocalizer 比對地圖包錨定（不重啟 OpenVINS）；可以限速遙控，慢慢開到建圖時走過的地方")
            return
        self.get_logger().error(f"{reason}，判定 VIO 失效（第 {self.faults} 次）：停車並重啟 OpenVINS")
        if self.match:
            pids = kill_matching(self.match)
            self.get_logger().info(f"已結束 OpenVINS 程序：{pids}")
            # OpenVINS 收到 SIGTERM 後偶爾卡在結束流程（glibc tpp.c 錯誤）沒有退出，閉環腳本的迴圈已經啟動新的一份；
            # 舊的若還在發布位姿，兩份互相干擾，重新定位一直失敗（gt_m1b 第 3 次連續失效 13 次，更新紀錄 017）
            timer = None

            def force_kill() -> None:
                timer.cancel()
                alive = still_alive(pids)
                for pid in alive:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except OSError:
                        pass
                if alive:
                    self.get_logger().warn(f"OpenVINS 程序 {alive} 收到 SIGTERM 3 秒後仍未結束，已強制結束")
            timer = self.create_timer(3.0, force_kill)
        self.detector.reset()
        self.slow_detector.reset()
        self.last_vio = None


def main() -> int:
    rclpy.init()
    node = VioGuard()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.get_logger().info(f"失效次數 {node.faults}，正常導航中啟用靜止提示 {node.drift_hints} 次，脫困（前進或倒退） {node.escapes} 次、"
                               f"判定卡住 {node.stalls} 次")
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
