"""對建圖圈重新定位：讓導航期間的位姿與地圖保持一致（概念同 AMCL 修正雷射定位的漂移）。

建圖階段：每隔一段距離或角度存一個關鍵幀（灰階影像的 ORB 特徵、深度、相機在 map 座標的位姿）。
定位階段：定期拿當下影像與「3D 點落在目前畫面裡最多」的關鍵幀匹配（visible_keyframes，不限距離，更新紀錄 020）→ 由關鍵幀深度得到 3D 點 → PnP 求當下相機在 map 座標的位姿 →
與 VIO 推得的位姿比較，得到修正量（只修航向與平移，4 自由度，保留 VIO 的重力方向）→ 發布新的 map → odom。

錯誤修正的防線（更新紀錄 011）：
  - 一致性：連續兩次的解彼此吻合（consistency_m、consistency_deg 內）才接受，發布兩者平均
  - 累計上限：累計修正量 ≤ budget_base_m + budget_per_m × 行駛距離（VIO 合理的漂移量）；
    VIO 重啟、重新錨定後的前 fresh_window_m 公尺改用 fresh_budget_per_m
  - 關鍵幀暖機：深度開始輸出後的前 keyframe_warmup_s 秒不存關鍵幀（單目深度的尺度係數還在收斂）

VIO 重啟後的全域模式（收到 /vio_guard/reset）：VIO 換了新座標，不再依當下位姿挑候選，
改為比對全部關鍵幀、取匹配最多的幾張做 PnP。每張的 RANSAC 內點連同當時的 VIO 位姿存成一個「視角」；
最近 anchor_window_s 秒內的視角合計夠多、方向差夠大時，所有對應點一起解 map → odom 的 4 自由度錨點
（multiview_anchor），重投影誤差夠小才發布 /reloc/anchor（更新紀錄 018）。
原因：在建圖圈沒看過的房間內部只能對遠處的關鍵幀匹配，單張 PnP 的錨點彼此差 0.5–1 m、10°，連續投票湊不滿，
靜止時同一個畫面重算的結果又會「一致」但不獨立。vio_guard 恢復時會原地掃描，掃描期間 VIO 的旋轉誤差 < 0.2°、
位移 1–3 cm，所以不同方向的觀測可以合起來解。
建圖圈中失效時，先丟掉 rollback_s 秒內建立的關鍵幀（VIO 發散到判定失效之間的位姿是錯的），
建圖圈走過的距離退回最後一個保留的關鍵幀；重新錨定後繼續建圖（更新紀錄 017）。

迴環修正（建圖圈結束、車子回到出發點附近時呼叫 ~/close_loop）：只拿建圖圈前段的關鍵幀做 PnP，
連續 anchor_votes 次一致後得到整圈累積的漂移 D；關鍵幀依走過的距離比例套用部分修正，map → odom 一次修正到位
（/reloc/anchor），並發布 /reloc/loop_closed（JSON）讓 live_mapper 用同樣的比例重建地圖。

外觀迴環（loop_detect，更新紀錄 081）：建圖圈每存一個關鍵幀，就對走過距離差 ≥ loop_min_gap_m 的所有舊關鍵幀比 ORB、前幾名做 PnP
（nav/posegraph.py detect_loops，不看 VIO 位置），存起來給位姿圖用（PnP 內點 ≥ loop_edge_min_inliers、通過 loop_support 的連續性檢查）。
預設不再用 050 的 VIO 位置篩選（漂移大時真的迴環被擋掉；模擬裡錯的邊也比較多）。
close_loop 開始後 loop_fallback_s 秒還沒成功（車子沒停回出發的位置和方向），改用途中的迴環跑位姿圖（沒有迴環量測那一條）。

切換：ros2 service call /relocalizer/localize std_srvs/srv/SetBool "{data: true}"
深度來源與建圖相同（模擬時為真值深度，部署時為校正後的單目深度）。
"""

from __future__ import annotations

import dataclasses
import json
import math
import sys
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from nav_msgs.msg import Path as PathMsg
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Empty, Int32, String
from std_srvs.srv import SetBool, Trigger
from tf2_ros import Buffer, TransformException, TransformListener

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mapping.occupancy import GridSpec  # noqa: E402
from mapping.scan_match import LikelihoodField, ScanMatchParams, correction_matrix, match, scan_points  # noqa: E402
from nav.hamming import RatioMatcher  # noqa: E402
from nav.posegraph import correction2, correction_matrix2, depth_odom_edges, detect_loops, lap_graph, pose2  # noqa: E402
from nav.live_mapper import scan_ok, transform_to_matrix  # noqa: E402
from nav.slam_tf_bridge import matrix_to_quat, partial_loop_correction, quat_to_matrix, rot_z, se3, yaw_of  # noqa: E402


def loop_drift_limit(base_m: float, frac: float, traveled_m: float) -> float:
    """終點對起點迴環量測可接受的最大漂移（114）：固定下限 base_m，建圖圈越長越寬（frac × 走過距離）。"""
    return max(base_m, frac * traveled_m)


@dataclass
class Keyframe:
    t_map_cam: np.ndarray
    keypoints: np.ndarray      # (N, 2) 像素
    descriptors: np.ndarray    # (N, 32) ORB
    points_map: np.ndarray     # (N, 3) map 座標，深度無效的為 nan
    traveled: float = 0.0      # 建立時建圖圈已走的距離（迴環修正的比例用）
    stamp: float = 0.0         # 影像時間戳（秒），VIO 失效回滾用
    origin: bool = False       # 出發前靜止時存的起點關鍵幀（VIO 還沒漂移，迴環修正的基準）
    nav: bool = False          # 導航中定位可信時補存的關鍵幀（只給一般重新定位用）
    after_recovery: bool = False   # 建圖圈中 VIO 失效、重新錨定後的第一個關鍵幀：和前一個之間的相鄰邊在位姿圖裡斷開（092）


def visible_keyframes(keyframes: list[Keyframe], t_map_cam: np.ndarray, intr: np.ndarray, k: int = 4,
                      min_cos: float = 0.5, scale_range: tuple[float, float] = (0.5, 2.0), min_visible: int = 30,
                      max_points: int = 200) -> list[Keyframe]:
    """依「關鍵幀的 3D 點有多少落在目前預測的畫面裡」挑比對候選，不限關鍵幀與車子的距離。
    點要在相機前方、影像範圍內，且目前距離 / 建立時距離在 scale_range 內（ORB 金字塔能涵蓋的尺度變化）；
    關鍵幀朝向與目前朝向差 < 60°（min_cos）。
    原本只取 2 m 內的關鍵幀：建圖圈只繞外圈，車子在房間內部時幾乎沒有候選，demo_interior12 錨定後
    一般重新定位 74 次只接受 7 次（更新紀錄 020）。"""
    w, h = 2.0 * intr[0, 2], 2.0 * intr[1, 2]
    inv = np.linalg.inv(t_map_cam)
    here, fwd = t_map_cam[:3, 3], t_map_cam[:3, 2]
    scored = []
    for kf in keyframes:
        if float(kf.t_map_cam[:3, 2] @ fwd) <= min_cos:
            continue
        pts = kf.points_map[np.all(np.isfinite(kf.points_map), axis=1)]
        if len(pts) > max_points:
            pts = pts[:: len(pts) // max_points + 1]
        if len(pts) == 0:
            continue
        uv, z = project(inv, pts, intr)
        ratio = np.linalg.norm(pts - here, axis=1) / np.maximum(np.linalg.norm(pts - kf.t_map_cam[:3, 3], axis=1), 1e-3)
        ok = ((z > 0.1) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
              & (ratio >= scale_range[0]) & (ratio <= scale_range[1]))
        n = int(ok.sum())
        if n >= min_visible:
            scored.append((n, kf))
    scored.sort(key=lambda x: -x[0])
    return [kf for _, kf in scored[:k]]


_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], np.uint8)


def guided_matches(kp_xy: np.ndarray, desc: np.ndarray, kf: Keyframe, t_cam_map: np.ndarray, intr: np.ndarray,
                   radius_px: float = 60.0, max_hamming: int = 64, ratio: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    """依預測位姿把關鍵幀的 3D 點投影到目前影像，只在投影點 radius_px 內的特徵點中找描述子最像的（ORB-SLAM 的
    search by projection）。視角差大時全域暴力匹配加比例測試幾乎找不到對的匹配（demo 的房間內部「PnP 內點太少」
    佔一般重新定位的 70%，更新紀錄 020）；VIO 的漂移通常 < 0.5 m、幾度，投影誤差在 60 px 內。
    回傳 (地圖 3D 點 N×3, 像素 N×2)；同一個目前特徵點只保留最好的一個匹配。"""
    from scipy.spatial import cKDTree

    if len(kp_xy) == 0:
        return np.zeros((0, 3)), np.zeros((0, 2))
    w, h = 2.0 * intr[0, 2], 2.0 * intr[1, 2]
    idx = np.flatnonzero(np.all(np.isfinite(kf.points_map), axis=1))
    uv, z = project(t_cam_map, kf.points_map[idx], intr)
    vis = (z > 0.1) & (uv[:, 0] >= -radius_px) & (uv[:, 0] < w + radius_px) & (uv[:, 1] >= -radius_px) & (uv[:, 1] < h + radius_px)
    idx, uv = idx[vis], uv[vis]
    near = cKDTree(kp_xy).query_ball_point(uv, radius_px)
    counts = np.array([len(n) for n in near])
    if counts.sum() == 0:
        return np.zeros((0, 3)), np.zeros((0, 2))
    pj = np.repeat(idx, counts)                       # 每一對 (關鍵幀點, 目前特徵點)
    pq = np.concatenate([np.asarray(n, int) for n in near if n])
    d = _POPCOUNT[np.bitwise_xor(desc[pq], kf.descriptors[pj])].sum(axis=1)
    order = np.lexsort((d, pj))                       # 依關鍵幀點分組、組內距離由小到大
    pj, pq, d = pj[order], pq[order], d[order]
    first = np.r_[True, pj[1:] != pj[:-1]]
    second_d = np.full(len(d), np.inf)
    has_second = np.r_[pj[1:] == pj[:-1], False] & first
    second_d[has_second] = d[np.flatnonzero(has_second) + 1]
    keep = first & (d <= max_hamming) & (d <= ratio * second_d)
    pj, pq, d = pj[keep], pq[keep], d[keep]
    if len(pj) == 0:
        return np.zeros((0, 3)), np.zeros((0, 2))
    order = np.lexsort((d, pq))                       # 同一個目前特徵點只留距離最小的
    pj, pq = pj[order], pq[order]
    uniq = np.r_[True, pq[1:] != pq[:-1]]
    return kf.points_map[pj[uniq]], kp_xy[pq[uniq]]


def trusted_pose(history, cutoff: float) -> np.ndarray | None:
    """history 為 (時間, T_map_cam)，依時間排序；回傳時間 ≤ cutoff 的最後一個位姿（VIO 開始發散前），沒有則 None。"""
    for t, pose in reversed(history):
        if t <= cutoff:
            return pose
    return None


def drifted_views(base_xys, xy, max_shift_m: float) -> list[int]:
    """全域重新定位時車子只停著或原地轉，各視角 VIO 的 base 位置應該相同。和目前差超過 max_shift_m 的視角，
    表示 VIO 在兩者之間漂了、不在同一個 odom 座標，不能一起解（b25_s57：VIO 原地轉時漂 1.0 m，把漂移前後的視角
    一起解，內點 63% 通過，錨點差 0.4 m，更新紀錄 028）。回傳要丟掉的視角索引。"""
    return [i for i, b in enumerate(base_xys) if math.hypot(b[0] - xy[0], b[1] - xy[1]) > max_shift_m]


def sessions_agree(entries: list[tuple[float, tuple[float, float]]], min_sessions: int, max_spread_m: float) -> bool:
    """entries 為 (VIO 段的識別, base 在 map 的 xy)。每段取最後一筆，至少 min_sessions 段、兩兩距離都 ≤ max_spread_m。"""
    latest: dict[float, tuple[float, float]] = {}
    for sid, xy in entries:
        latest[sid] = xy
    pts = list(latest.values())
    return len(pts) >= min_sessions and all(math.hypot(a[0] - b[0], a[1] - b[1]) <= max_spread_m
                                            for i, a in enumerate(pts) for b in pts[i + 1:])


def cam_heading(t: np.ndarray) -> float:
    """相機（光學座標，z 朝前）在水平面上的朝向。"""
    return math.atan2(t[1, 2], t[0, 2])


def fallback_anchor(fallback_pose: np.ndarray, t_odom_cam: np.ndarray, t_base_cam: np.ndarray | None,
                    predicted: float | None) -> tuple[np.ndarray, float]:
    """用失效前的位姿接續時的 map → odom 錨點（xy, yaw）。fallback_pose 是回滾截止時相機在 map 的位姿，t_odom_cam 是現在相機在新 odom 的位姿。
    恢復期間 vio_guard 會原地掃描，車子現在的朝向和截止時不同：有朝向先驗（HeadingPrior：截止前的地圖朝向加上舊、新 VIO 的旋轉，
    陀螺儀推算、準）時用它當相機現在的朝向，位置用截止時 base 的位置（原地轉 base 不動）。
    原本假設相機沒動，b26_s33 掃描轉了 120°，接續的錨點朝向錯 119°，後半圈的關鍵幀與地圖都建在轉歪的座標裡，
    迴環修正比對到的也是它們，0/4（更新紀錄 031）。沒有朝向先驗時照舊。"""
    if predicted is None or t_base_cam is None:
        est = fallback_pose @ np.linalg.inv(t_odom_cam)
        return est[:2, 3], yaw_of(est[:3, :3])
    base_cut = fallback_pose @ np.linalg.inv(t_base_cam)
    t_odom_base = t_odom_cam @ np.linalg.inv(t_base_cam)
    yaw = predicted - cam_heading(t_odom_cam)          # 錨點的航向 = 相機在 map 的朝向 − 在 odom 的朝向
    r = rot_z(yaw)[:2, :2]
    return base_cut[:2, 3] - r @ t_odom_base[:2, 3], math.atan2(math.sin(yaw), math.cos(yaw))


def angle_diff_deg(a: float, b: float) -> float:
    return abs(math.degrees(math.atan2(math.sin(a - b), math.cos(a - b))))


def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def view_fallback(views, base_xy, max_shift_m: float | None, agree_m: float, agree_deg: float,
                  prior_yaw: float | None = None):
    """要用失效前的位姿接續時，改用這段 VIO 的 ORB 單張錨點（更新紀錄 088）。
    接續的位置是回滾截止（判定失效前 rollback_s 秒）時的位置，之後車子又開了幾秒，誤差約為這段距離：
    有建圖圈紀錄的 5 次接續，錨定後地圖偏 0.45–1.16 m（12-04 doubt_a s11 0.73 m，導航第二個目標鎖死）；
    同一段恢復裡的單張錨點彼此差 ≤ 0.04 m，換成它們地圖約偏 0.02–0.30 m。單張錨點湊不成多視角解是因為點數或方向差不夠，不是互相矛盾。
    views 為 global_localize 收集的 (時間, T_odom_cam, 點, 像素, 錨點 T_map_odom, 內點數, base 在 odom 的 xy)。
    只用 base 和現在差不到 max_shift_m 的（車子沒有平移，差了表示 VIO 在漂，同 drifted_views）；
    取內點合計最多的一群（錨點平移差 ≤ agree_m），這群的內點要是矛盾視角（離這群 > 2 × agree_m）合計的兩倍以上，
    回傳 (xy, yaw, 個數, 內點)，否則 None。差 agree_m 到 2 × agree_m 之間的不算支持也不算矛盾。
    max_shift_m 為 None：車子在恢復中會被遙控開動（vio_guard recovery_motion=manual），位置差不代表漂移，不篩（093）。
    朝向：有 prior_yaw（朝向先驗換算的錨點航向）就用它，位置用各視角 PnP 的相機在 map 的位置換算；沒有時這群的航向都在
    agree_deg 內才取平均，否則放棄。12-08 實車：車子停著的 3 s 內三個單張錨點航向就散了 106.6–113.7°，先驗是 105.0°；
    終點對起點的殘差用單張航向剩 −16°、用先驗剩 −7.5°（外觀迴環邊量到的 VIO 航向漂移 −8.7–+1.9°）（更新紀錄 093）。"""
    cand = [v for v in views if max_shift_m is None
            or math.hypot(v[6][0] - base_xy[0], v[6][1] - base_xy[1]) <= max_shift_m]
    if not cand:
        return None
    best = None
    for v in cand:
        grp = [w for w in cand if math.hypot(w[4][0, 3] - v[4][0, 3], w[4][1, 3] - v[4][1, 3]) <= agree_m]
        n = sum(w[5] for w in grp)
        if best is None or n > best[0]:
            best = (n, grp)
    n, grp = best
    gxy = np.median(np.array([[w[4][0, 3], w[4][1, 3]] for w in grp]), axis=0)
    far = sum(v[5] for v in cand if math.hypot(v[4][0, 3] - gxy[0], v[4][1, 3] - gxy[1]) > 2 * agree_m)
    if n < 2 * far:   # 和矛盾的群差不多時不知道哪個對
        return None
    yaws = np.array([yaw_of(w[4][:3, :3]) for w in grp])
    if prior_yaw is None:
        if max(angle_diff_deg(a, b) for a in yaws for b in yaws) > agree_deg:
            return None
        return gxy, float(np.angle(np.exp(1j * yaws).mean())), len(grp), n
    # 錨點航向換成先驗後，保留各視角 PnP 的相機在 map 的位置：平移 = 相機 map 位置 − R(先驗) · 相機 odom 位置
    c, s_ = math.cos(prior_yaw), math.sin(prior_yaw)
    xys = []
    for w in grp:
        pm, po = (w[4] @ w[1])[:2, 3], w[1][:2, 3]
        xys.append((pm[0] - (c * po[0] - s_ * po[1]), pm[1] - (s_ * po[0] + c * po[1])))
    return np.median(np.array(xys), axis=0), float(prior_yaw), len(grp), n


class HeadingPrior:
    """VIO 重啟後相機在地圖上的朝向（推算）＝ 失效前可信時刻的朝向 + 舊 VIO 到最後一筆位姿又轉的角度 + 新 VIO 轉的角度。
    恢復期間車子只會原地轉，VIO 量得到轉了多少（陀螺儀主導，誤差 < 0.2°）；舊的 OpenVINS 一直量到被結束為止。
    b22_s33：轉角處失效，判定前 1 s 到車子停下又轉了 13°，只用判定前 1 s 的朝向會差 14°，對的錨點全被拒絕（更新紀錄 025）。
    角度都是相機光軸在水平面的朝向（cam_heading）。"""

    def __init__(self, max_gap_s: float = 12.0):
        self.max_gap_s = max_gap_s   # 新 VIO 太久沒出來時 vio_guard 會盲掃（重啟後 15 s），期間轉了多少不知道
        self.ref = None              # 這段 VIO 第一筆位姿時相機在地圖的朝向
        self.first_yaw = None        # 這段 VIO 第一筆位姿的朝向（odom）
        self.last_yaw = None         # 最新一筆（失效後到新的 VIO 出來前是舊 VIO 的最後幾筆）
        self.pending = None          # (舊 VIO 的參考朝向（odom）, 同一時刻的地圖朝向)，新的 VIO 開始時結算

    def update(self, yaw: float) -> None:
        self.last_yaw = yaw

    def reset(self, trusted: tuple[float, float] | None, chained: bool, waiting: bool) -> None:
        """VIO 判定失效。trusted：(失效前可信時刻的地圖朝向, 同一時刻的 odom 朝向)，連續重啟的第一次才用；
        chained：恢復中又失效；waiting：上次重啟後新的 VIO 一直沒有位姿（期間可能盲掃過）。"""
        if not chained:
            self.pending = None if trusted is None else (trusted[1], trusted[0])
        elif waiting or self.ref is None or self.first_yaw is None:
            self.pending = None
        else:
            self.pending = (self.first_yaw, self.ref)
        self.ref = None

    def new_session(self, first_yaw: float | None, gap_s: float) -> None:
        """新的 VIO 的第一筆位姿（在 update 之前呼叫，last_yaw 還是舊 VIO 的最後一筆）。"""
        self.ref = None
        if self.pending is not None and None not in (self.last_yaw, first_yaw) and gap_s <= self.max_gap_s:
            ref_yaw, heading = self.pending
            self.ref = heading + wrap(self.last_yaw - ref_yaw)
        self.pending = None
        self.first_yaw = first_yaw

    def predict(self, yaw_now: float) -> float | None:
        if self.ref is None or self.first_yaw is None:
            return None
        return self.ref + (yaw_now - self.first_yaw)


def view_travel(base_xys) -> float:
    """視角之間車子位置的最大距離（m）。"""
    pts = [p for p in base_xys if p is not None]
    return max((math.hypot(a[0] - b[0], a[1] - b[1]) for a in pts for b in pts), default=0.0)


def starts_new_vio(prev_t: float | None, t: float, reset_t: float, min_gap_s: float = 1.0) -> bool:
    """VIO 重啟（reset_t）後，時間戳 t 的位姿是不是新的 VIO 的第一筆。舊的 OpenVINS 收到結束訊號後還會再發幾筆位姿
    （和前一筆連續）；新的要先初始化，和前一筆至少隔幾秒（實測 3.6–6.4 s）。"""
    return t >= reset_t and (prev_t is None or t - prev_t > min_gap_s)


def rollback_keyframes(keyframes: list[Keyframe], cutoff: float) -> tuple[list[Keyframe], float]:
    """丟掉時間戳 ≥ cutoff 的關鍵幀；回傳保留的關鍵幀與最後一個的走過距離（建圖圈距離退回這裡）。
    起點關鍵幀一定保留：它是出發前車子還沒動時存的，VIO 還沒開始漂。033 讓起步發散在出發後幾秒就被抓到，
    b31_s3 起點關鍵幀存下 4.9 s 後就判定失效、被回滾丟掉，之後 120 s 每次都是「沒有關鍵幀」（更新紀錄 037）。"""
    kept = [kf for kf in keyframes if kf.stamp < cutoff or kf.origin]
    return kept, (kept[-1].traveled if kept else 0.0)


def correction_4dof(t_map_cam_reloc: np.ndarray, t_map_cam_vio: np.ndarray) -> np.ndarray:
    """左乘到 map 座標的修正量，只保留航向與水平平移。"""
    full = t_map_cam_reloc @ np.linalg.inv(t_map_cam_vio)
    yaw = yaw_of(full[:3, :3])
    r = rot_z(yaw)
    # 讓修正後的相機水平位置等於重新定位的結果
    p_vio = t_map_cam_vio[:3, 3]
    p_reloc = t_map_cam_reloc[:3, 3]
    t = np.array([p_reloc[0], p_reloc[1], 0.0]) - r @ np.array([p_vio[0], p_vio[1], 0.0])
    return se3(r, t)


def consistent(a, b, max_m: float, max_deg: float) -> bool:
    """兩次修正 (shift_xy, yaw) 是否吻合。"""
    return (float(np.linalg.norm(np.asarray(a[0]) - np.asarray(b[0]))) <= max_m
            and abs(math.degrees(math.atan2(math.sin(a[1] - b[1]), math.cos(a[1] - b[1])))) <= max_deg)


def correction_budget(cfg: dict, traveled: float, fresh: bool, narrow: bool = False) -> float:
    """累計修正量上限（公尺）。fresh：VIO 重啟後，前 fresh_window_m 公尺用較大的漂移率。
    narrow：錨點是方向差不足時靠朝向先驗接受的，沿視線方向可能差 0.5 m（標準差只算像素雜訊，算不到地圖點的誤差），
    起始上限改用 narrow_budget_base_m，讓之後的一般重新定位修得回來（b25_s3：錨點差 0.53 m，修正 0.59 m 後被 0.35 m 的上限擋住，
    之後一直差 0.3–0.4 m、在窄處卡住，更新紀錄 029）。只用在錨定後的前 narrow_window_m 公尺：錨點錯的話，一般重新定位
    在錨定後幾秒就會量到（b25_s3 是 2 s）；之後還放寬只會多放行錯的修正（b26_s11：好的窄視角錨點之後開了 4 m，
    建圖圈漂 1.66 m 的地圖上接受了一串錯的修正，其中最後兩個（0.28、0.16 m）超過一般上限、是放寬才通過的，誤差 0.96 → 1.18 m，
    車子擦到障礙物）。"""
    wide = narrow and traveled < cfg["narrow_window_m"]
    budget = (cfg["narrow_budget_base_m"] if wide else cfg["budget_base_m"]) + cfg["budget_per_m"] * traveled
    if fresh:
        budget += (cfg["fresh_budget_per_m"] - cfg["budget_per_m"]) * min(traveled, cfg["fresh_window_m"])
    return budget


def weak_large_correction(shift_m: float, inliers: int, cfg: dict) -> bool:
    """大的一般修正要有足夠的內點。b11–b25 接受的 1704 個修正，依「相對地圖」的誤差（真值加上建圖圈同一位置的地圖偏差）：
    ≥ 0.5 m 而內點 < 100 的 13 個有 12 個讓誤差變大（中位數 +0.52 m）；內點 ≥ 100 的 15 個有 10 個變小（更新紀錄 029）。"""
    return shift_m >= cfg["large_corr_m"] and inliers < cfg["large_corr_min_inliers"]


def project(t_map_cam_inv: np.ndarray, pts_map: np.ndarray, intr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """map 座標的點投影到相機（t_map_cam_inv = T_cam_map）；回傳像素與深度。"""
    pc = pts_map @ t_map_cam_inv[:3, :3].T + t_map_cam_inv[:3, 3]
    z = pc[:, 2]
    zs = np.where(z > 0.05, z, 0.05)
    uv = np.stack([intr[0, 0] * pc[:, 0] / zs + intr[0, 2], intr[1, 1] * pc[:, 1] / zs + intr[1, 2]], axis=1)
    return uv, z


def multiview_anchor(views, intr: np.ndarray, x0s, inlier_px: float = 3.0):
    """多視角錨點：views 為 (T_odom_cam, 地圖 3D 點 N×3, 影像 2D 點 N×2)。
    VIO 給出各視角之間準確的相對位姿，所有對應點一起解 map → odom，Huber 損失壓低錯誤匹配。
    解 6 自由度：重新初始化的 VIO 與建圖時的重力方向差 0.5–2°，只解 (x, y, yaw) 的話 3 m 外的點會偏約 8 px，
    全部被當成外點（demo_interior9）。發布時再取 (x, y, yaw)。
    x0s 為初值（各視角單獨 PnP 的 4×4 錨點）；回傳 (錨點 4×4, 內點數, 內點 RMS 像素, 標準差 (σx, σy, σyaw))。
    標準差由內點的 Jacobian 估計（σ² (JᵀJ)⁻¹）。"""
    from scipy.optimize import least_squares

    cams = [np.linalg.inv(t_odom_cam) for t_odom_cam, _, _ in views]
    pts = [p for _, p, _ in views]
    obs = [u for _, _, u in views]

    def anchor_of(x):
        r, _ = cv2.Rodrigues(np.asarray(x[3:], float))
        return se3(r, x[:3])

    def residual(x):
        a_inv = np.linalg.inv(anchor_of(x))
        out = []
        for cam, p, u in zip(cams, pts, obs):
            uv, z = project(cam @ a_inv, p, intr)
            r = uv - u
            r[z <= 0.05] = 100.0       # 跑到相機後面：當成大誤差
            out.append(r.ravel())
        return np.concatenate(out)

    best = None
    for a0 in x0s:
        rv, _ = cv2.Rodrigues(np.ascontiguousarray(a0[:3, :3]))
        sol = least_squares(residual, np.concatenate([a0[:3, 3], rv[:, 0]]), loss="huber", f_scale=2.0, max_nfev=300)
        if best is None or sol.cost < best.cost:
            best = sol
    r = residual(best.x).reshape(-1, 2)
    err = np.linalg.norm(r, axis=1)
    inl = err < inlier_px
    rms = float(np.sqrt(np.mean(err[inl] ** 2))) if inl.any() else math.inf
    jac = best.jac.reshape(-1, 2, 6)[inl].reshape(-1, 6)
    sigma = (math.inf, math.inf, math.inf)
    try:
        cov = np.linalg.inv(jac.T @ jac) * max(rms, 0.5) ** 2
        d = np.diag(cov)[[0, 1, 5]]   # 旋轉向量的 z 分量 ≈ yaw（傾角小）
        # 內點太少或幾何退化時 JᵀJ 接近奇異，反矩陣的對角線可能是負的或非有限（demo_interior11 的 math domain error
        # 讓 relocalizer 整個結束，之後 13 次重啟都無法錨定）
        if np.all(np.isfinite(d)) and np.all(d > 0):
            sigma = tuple(float(math.sqrt(v)) for v in d)
    except np.linalg.LinAlgError:
        pass
    return anchor_of(best.x), int(inl.sum()), rms, sigma


def plausible_anchor(anchor: np.ndarray, max_tilt_deg: float = 8.0, max_z_m: float = 0.5, max_xy_m: float = 50.0) -> bool:
    """單張 PnP 的 map → odom 錨點是否合理：兩者都以重力為 z 軸，傾角只差重新初始化的誤差（0.5–2°），高度差很小。
    退化的 PnP 會給出 1e12 m 之類的錨點（demo_interior11），當作多視角的初值會把求解帶壞。"""
    if not np.all(np.isfinite(anchor)):
        return False
    tilt = math.degrees(math.acos(float(np.clip(anchor[2, 2], -1.0, 1.0))))
    # VIO 重啟後 odom 原點就在車子當下的位置，錨點的平移不會超出場地範圍
    return tilt <= max_tilt_deg and abs(anchor[2, 3]) <= max_z_m and float(np.hypot(anchor[0, 3], anchor[1, 3])) <= max_xy_m


def mv_fail_reasons(n_inl: int, total: int, rms: float, blocked: bool, uncertain: bool, cfg) -> list[str]:
    """多視角錨點沒通過的條件（全部列出，空 = 通過）。更新紀錄 178：原本只寫第一個，
    「位置在地圖的障礙物上」會蓋住內點比例太低（紀錄 177）。判斷條件和原本相同。"""
    reasons = []
    need = max(0.5 * total, 0.8 * cfg["mv_min_inliers"])
    if n_inl < need:
        reasons.append(f"內點 {n_inl} 低於門檻 {need:.0f}（{n_inl / max(total, 1):.0%}）")
    if rms > cfg["mv_max_rms_px"]:
        reasons.append(f"RMS {rms:.2f} px 超過 {cfg['mv_max_rms_px']:.1f}")
    if blocked:
        reasons.append("位置在地圖的障礙物上")
    if uncertain:
        reasons.append("不確定度太大")
    return reasons


def occupied_near(grid: np.ndarray, origin_xy, resolution: float, xy, radius: float) -> bool:
    """地圖（OccupancyGrid 的 data，H×W，100 = occupied）在 xy 半徑 radius 內有沒有 occupied 格。"""
    r = int(math.ceil(radius / resolution))
    i, j = int((xy[0] - origin_xy[0]) / resolution), int((xy[1] - origin_xy[1]) / resolution)
    # 視窗先夾在地圖範圍內：負的上界不能直接當切片（Python 會從尾端算），b26_s3 在地圖外 0.4 m 時因此出錯
    j0, j1 = max(0, j - r), min(grid.shape[0], max(0, j + r + 1))
    i0, i1 = max(0, i - r), min(grid.shape[1], max(0, i + r + 1))
    if j0 >= j1 or i0 >= i1:
        return False
    v, u = np.mgrid[j0:j1, i0:i1]
    inside = (u - i) ** 2 + (v - j) ** 2 <= r * r
    return bool(np.any((grid[j0:j1, i0:i1] == 100) & inside))


def occupied_dist(grid: np.ndarray, origin_xy, resolution: float, xy, max_r: float) -> float:
    """xy 到地圖上最近 occupied 格（中心）的距離；max_r 內沒有就回傳 max_r。"""
    r = int(math.ceil(max_r / resolution))
    i, j = int((xy[0] - origin_xy[0]) / resolution), int((xy[1] - origin_xy[1]) / resolution)
    j0, i0 = max(0, j - r), max(0, i - r)
    vv, uu = np.nonzero(grid[j0:max(0, j + r + 1), i0:max(0, i + r + 1)] == 100)
    if len(uu) == 0:
        return max_r
    d = np.hypot(origin_xy[0] + (uu + i0 + 0.5) * resolution - xy[0], origin_xy[1] + (vv + j0 + 0.5) * resolution - xy[1])
    return float(min(d.min(), max_r))


def correction_into_obstacle(grid: np.ndarray, origin_xy, resolution: float, pre_xy, post_xy, radius: float) -> bool:
    """修正把相機推到地圖障礙物旁（radius 內）而且比修正前更近：車子不可能在那裡，修正是錯的。
    修正前就在障礙物旁（例如錨點有誤差）、修正往外推的不擋。"""
    d_post = occupied_dist(grid, origin_xy, resolution, post_xy, 2 * radius)
    return d_post < radius and d_post < occupied_dist(grid, origin_xy, resolution, pre_xy, 2 * radius) - 0.02


def consistent_views(views: list, t_odom_cam: np.ndarray, max_m: float = 0.4, max_deg: float = 15.0) -> list:
    """挑出單張錨點彼此一致、內點總數最多的一組視角（151）。比的是各錨點算出的「相機現在在地圖的哪裡、朝哪裡」。
    views 的 [4] 是單張錨點（map ← odom）、[5] 是內點數。12-17 實車認錯地方的畫面和對的混在一起解，1517 點只剩 63 點吻合。
    0.4 m / 15°：定位成功那次（182347）同一方向的單張錨點差 0.1 m 以內。"""
    poses = [v[4] @ t_odom_cam for v in views]
    heads = [math.atan2(p[1, 2], p[0, 2]) for p in poses]
    best: list = []
    for i, p in enumerate(poses):
        group = [v for v, q, h in zip(views, poses, heads)
                 if np.linalg.norm(q[:2, 3] - p[:2, 3]) <= max_m and angle_diff_deg(h, heads[i]) <= max_deg]
        if sum(v[5] for v in group) > sum(v[5] for v in best):
            best = group
    return best


def mv_uncertain(sig_m: float, sig_deg: float, narrow: bool, cfg: dict) -> bool:
    """多視角解的不確定度太大。方向差不足（narrow，靠朝向先驗放寬）時位置的要求更嚴：b22_s57 兩個視角、方向差 0°、
    標準差 0.054 m 的錨點錯 0.83 m；放寬後接受的其他錨點標準差 0.003–0.008 m、誤差 0.06–0.16 m（更新紀錄 025）。"""
    return sig_m > (cfg["mv_narrow_max_sigma_m"] if narrow else cfg["mv_max_sigma_m"]) or sig_deg > cfg["mv_max_sigma_deg"]


def scan_verdict(r, cfg: dict) -> str:
    """錨點位置上的深度和地圖比對的結論（更新紀錄 046）。用對得上的點的比例判斷，不看尖度：demo046_gap_s33 的 3 個對的錨點
    比例 0.86–0.93、尖度 0.00–0.09（看著一面牆，沿牆方向不可觀）；4 個錯的錨點比例 0.07–0.21。
    「符合」：點夠多、比例高、要修的量小；「不符」：點夠多、在搜尋範圍內怎麼移都對不上；其餘「無法判斷」。"""
    if r is None or r.points < cfg["scan_min_points"]:
        return "無法判斷"
    if r.ratio < cfg["scan_reject_ratio"]:
        return "不符"
    if (r.ratio >= cfg["scan_confirm_ratio"] and r.shift <= cfg["scan_confirm_m"]
            and abs(math.degrees(r.dyaw)) <= cfg["scan_confirm_deg"]):
        return "符合"
    return "無法判斷"


def scan_doubtful(r, verdict: str, cfg: dict) -> bool:
    """多視角錨點的深度比對「無法判斷」、但要修的量很大：先不接受，繼續收集視角、換一張深度再比（更新紀錄 087）。
    086 稽核 230 個被接受的多視角錨點：誤差 > 0.4 m 的 13 個全是「無法判斷」且深度建議修正 ≥ 0.36 m
    （s57 第一個目標附近 2.48、1.95 m）；同條件下誤差 ≤ 0.2 m 的也有 47 個，所以是延後、不是丟掉這組視角。"""
    return cfg["scan_doubt_m"] > 0 and r is not None and verdict == "無法判斷" and r.shift >= cfg["scan_doubt_m"]


def scan_anchor_candidate(prior_base_xy, t_odom_cam: np.ndarray, t_base_cam: np.ndarray, predicted: float) -> np.ndarray:
    """掃描恢復的初始錨點（map → odom，4×4）：base 在失效前的 map 位置，相機朝向用朝向先驗（陀螺儀推算）。"""
    yaw = predicted - cam_heading(t_odom_cam)
    r = rot_z(yaw)
    t_odom_base = t_odom_cam @ np.linalg.inv(t_base_cam)
    t = np.array([prior_base_xy[0], prior_base_xy[1], 0.0]) - r @ np.array([t_odom_base[0, 3], t_odom_base[1, 3], 0.0])
    return se3(r, t)


def needs_keyframe(t_map_cam: np.ndarray, last: np.ndarray | None, dist_m: float, angle_deg: float) -> bool:
    if last is None:
        return True
    moved = np.linalg.norm(t_map_cam[:2, 3] - last[:2, 3])
    rel = t_map_cam[:3, :3].T @ last[:3, :3]
    turned = math.degrees(math.acos(np.clip((np.trace(rel) - 1) / 2, -1, 1)))
    return moved >= dist_m or turned >= angle_deg


class Relocalizer(Node):
    def __init__(self) -> None:
        super().__init__("relocalizer")
        p = self.declare_parameter
        p("image_topic", "/camera/image_raw")
        p("depth_topic", "/sim/depth")
        # 深度到了但同時間戳的影像還沒到時，最多等這麼久（秒）。預設 0：不等（模擬的影像通常比深度先到；實車深度由影像算出、一定比較晚）。
        # 模擬加手機劣化（run_nav_sim.sh DEGRADE）時影像多經過一個節點、晚 20–50 ms，不等的話每一張都配不到（更新紀錄 063）
        p("image_wait_s", 0.0)
        p("camera_info_topic", "/camera/camera_info")
        p("camera_frame", "camera_optical_frame")
        p("keyframe_dist_m", 0.3)
        p("keyframe_angle_deg", 15.0)
        p("localize_period_s", 1.0)
        # 恢復中（全域重新定位）每 0.5 s 試一次：視角和深度累積得比較快，GPU 比對一次約 22 ms（更新紀錄 052）
        p("global_period_s", 0.5)
        # 方向差不足時，有朝向先驗、離第一次失效這麼久就改由朝向先驗把關（原本 30 s，更新紀錄 024）。b51_s57：恢復開始後
        # 約 15 s 單張錨點就一致（差 < 5 cm），之後為了湊 45° 方向差又等了 5 s；放寬後仍檢查朝向（10°）、窄視角標準差 ≤ 0.02 m
        p("mv_relax_s", 15.0)
        p("gpu_match", True)   # ORB 暴力比對在 GPU 上算（需要 pixi 的 depth 環境；沒有 GPU 時自動用 CPU，結果相同）
        p("min_inliers", 30)
        p("max_correction_m", 1.5)
        p("max_correction_deg", 20.0)
        p("smoothing", 0.5)
        p("consistency_m", 0.15)
        p("consistency_deg", 3.0)
        p("budget_base_m", 0.3)
        p("narrow_budget_base_m", 0.6)   # 窄視角錨點之後的起始上限（見 correction_budget）
        p("narrow_window_m", 2.0)        # 放寬只用在錨定後的前這麼多公尺
        p("large_corr_m", 0.5)           # 這麼大的一般修正要有 large_corr_min_inliers 個內點（見 weak_large_correction）
        p("large_corr_min_inliers", 100)
        p("budget_per_m", 0.03)
        # VIO 重啟後（靜止中初始化，尺度與 bias 還沒收斂）漂移較快：重新錨定後的前 fresh_window_m 公尺放寬上限
        p("fresh_budget_per_m", 0.08)
        p("fresh_window_m", 20.0)
        p("keyframe_warmup_s", 10.0)
        p("anchor_votes", 3)
        p("anchor_window_s", 30.0)     # 全域重新定位只看最近這麼多秒的錨點
        # 147：載入地圖開機、還沒錨定過時保留久一點（VIO 沒重啟，視角仍在同一個座標系）。12-17 實車 30 s 內湊不到兩個認得出、
        # 差 45° 的方向，試了 7 分鐘。120 s 沒有量測依據：同一段錄影重播，30 s 第 135 s、120 s 第 128 s 錨定（各一次）
        p("boot_window_s", 120.0)
        p("view_max_shift_m", 0.15)     # 視角之間 VIO 的 base 位置最多差這麼多（車子沒有平移，見 drifted_views）
        p("chain_min_sessions", 3)      # 連續重啟時，跨幾段 VIO 的單張錨點一致就接受（見 sessions_agree）
        p("chain_max_spread_m", 0.15)
        p("chain_view_min_inliers", 15)  # 這串恢復超過 120 s（已經逾時重啟過）後，單一視角的內點門檻
        p("chain_fallback_s", 360.0)    # 建圖圈的恢復串超過這麼久還錨定不了，就算有其他關鍵幀也接續（更新紀錄 040）
        p("recovery_motion", "scan")    # vio_guard 的恢復方式；manual 時車子在恢復中會被遙控開動，不用「沒有平移」檢查漂移（093）
        p("fallback_views", 1)          # 1：接續時有一致的 ORB 單張錨點就用它、不用失效前的位姿（view_fallback，088）；0：照舊
        p("view_min_inliers", 20)       # 單一視角 RANSAC 內點至少這麼多才收進多視角估計
        p("mv_min_inliers", 150)        # 多視角估計的對應點總數下限
        p("mv_min_spread_deg", 45.0)    # 參與的視角朝向至少差這麼多（同一個畫面重算不算獨立）
        p("mv_max_rms_px", 2.0)
        p("mv_max_sigma_m", 0.10)       # 多視角解的位置標準差上限
        p("mv_max_sigma_deg", 2.0)
        # 開機定位（載入地圖包，100）沒有朝向先驗：恢復開始 mv_relax_s 後，視角的車子位置相距至少這麼遠（車子有平移、不是同一個畫面重算）
        # 而且深度和地圖「符合」時，方向差不足也接受（full093 重播載入：最後 20 s 的 10 個視角單張錨點差 1 cm、方向差都 0°）
        p("boot_narrow_travel_m", 0.5)
        p("mv_narrow_max_sigma_m", 0.02)   # 方向差不足、靠朝向先驗放寬時的位置標準差上限（見 mv_uncertain）
        # 掃描確認錨點（更新紀錄 046）：0 關、1 只記錄、2 套用。gap_s33 停在 0.70 m 的窄縫裡失效，不能掃描，視角方向差 0°，
        # 455 s 時就解出和真值差 0.09 m 的錨點，標準差 0.026 m 超過窄視角上限 0.02 m 被擋，同一個答案到 718 s 才接受（中間重啟 2 次）
        p("scan_anchor", 0)
        p("scan_min_points", 40)        # 落在地圖看過的格子上的點數
        p("scan_confirm_ratio", 0.7)    # 對得上的比例至少這麼多、修正量在 scan_confirm_m / deg 以內算「符合」
        p("scan_confirm_m", 0.10)
        p("scan_confirm_deg", 3.0)
        p("scan_reject_ratio", 0.35)    # 搜尋範圍內最好的比例都不到這個值算「不符」
        p("scan_max_sigma_m", 0.08)     # 深度符合時，多視角解的位置標準差上限放寬到這個值
        p("scan_doubt_m", 0.35)         # 深度「無法判斷」且建議修正 ≥ 這個值：多視角錨點先不接受（scan_doubtful，087；0.0 關閉）
        # 掃描恢復（導航中 VIO 失效後）：失效前的位置 + 朝向先驗當初始值，深度和地圖比對求錨點。gap_s33 停在窄縫裡不能掃描，
        # ORB 視角方向差 0°，恢復花了 455 s；深度只要看得到地圖上的東西就能定位
        p("scan_recover_shift_m", 0.6)   # 搜尋範圍：失效前幾秒 VIO 已經在發散，車子也還在開
        p("scan_recover_deg", 10.0)
        p("scan_recover_min_drop", 0.1)  # 位置只靠深度決定，要夠尖（不是沿牆可滑動）
        p("scan_recover_n", 3)           # 連續幾次一致才發布
        p("scan_recover_frames", 15)
        p("scan_recover_min_points", 60)     # 掃描恢復的錨點：點數、對得上的比例要比一般修正高（052）
        p("scan_recover_ratio", 0.8)
        p("scan_recover_edge", 0.8)          # 修正量超過搜尋範圍的這個比例不接受（邊上的解常是錯的）
        p("scan_recover_min_turn_deg", 10.0) # 一致的幾次之間相機至少轉這麼多（不同視角才算獨立）
        p("scan_recover_orb_veto_m", 0.3)    # 和一致的 ORB 單張錨點差這麼多就不發布
        p("keyframe_dump", "")
        # 地圖包（099）：map_save = 開始定位（localize true，迴環修正後）時把關鍵幀存到這個檔；map_load = 開機讀入關鍵幀，
        # 不跑建圖圈、直接定位模式，等 vio_guard 的開機恢復（start_unanchored）觸發全域重新定位來錨定
        p("map_save", "")
        p("map_load", "")
        p("loop_posegraph", False)       # 迴環修正用位姿圖優化（nav/posegraph.py，更新紀錄 050），否則照距離線性分攤           # 迴環修正時把建圖圈關鍵幀存到這個檔（離線分析）     # 累積最近幾張深度一起比對（全域重新定位每秒一張）
        p("scan_recover_agree_m", 0.06)
        p("scan_recover_agree_deg", 2.0)
        p("anchor_free_radius_m", 0.12)   # 錨定後相機位置這個半徑內不能有地圖上的 occupied 格（車子不可能在障礙物裡）
        p("corr_free_radius_m", 0.15)     # 一般重新定位的修正同理（見 correction_into_obstacle）
        p("loop_early_frac", 0.3)      # 迴環修正只比對建圖圈前段（走過距離的前 30%）的關鍵幀
        p("loop_max_m", 2.0)           # 整圈漂移超過這個值視為誤匹配
        # 114：上限隨建圖圈長度放寬 max(loop_max_m, loop_max_frac × 走過距離)。rs11（兩圈 51.6 m）6 次一致量到 2.20 m 被丟掉，
        # 退回只用途中迴環，地圖整體偏 0.75 m；實車 full090 44 m 漂 1.93 m（4.4%）。誤匹配仍要 anchor_votes 票一致
        p("loop_max_frac", 0.06)
        # 121：位姿圖加相近關鍵幀（走過 0.6–2 m）深度 PnP 的公制位移邊（nav/posegraph.depth_odom_edges），約束建圖圈尺度
        p("loop_depth_edges", False)
        p("loop_depth_edge_weight", 3.0)
        p("loop_depth_edge_min_inliers", 40)   # 60 時起步那段（VIO 尺度還沒穩）常只有 49–57 個內點被丟掉（rs21_A3、rs18_A2），更新紀錄 121
        p("loop_detect", True)         # 建圖圈每個關鍵幀找外觀迴環（位姿圖用，loop_posegraph 開才有作用）
        p("loop_top_k", 5)             # 外觀分數前幾名做 PnP
        p("loop_min_gap_m", 3.0)       # 走過距離差這麼多以上才算迴環
        p("lap_start_window_m", 2.0)   # 第一個關鍵幀之後這麼遠內存的算「出發點附近」（112：計建圖圈數）
        p("lap_min_inliers", 100)      # 對出發點附近的關鍵幀內點這麼多以上才算回到出發點（同 081 迴環接受門檻；路線中途經過出發點附近只有 35–43）
        p("loop_support_min", 1)       # 外觀迴環要有幾條相鄰的邊互相支持（nav/posegraph.py loop_support）
        p("loop_edge_min_inliers", 100)  # 外觀迴環的 PnP 內點下限（模擬 148 圈：全部配對 ≥ 30 時錯 30%，前 5 名 ≥ 100 + 支持時 1.4%，更新紀錄 081）
        p("loop_vio_gate", False)      # 位姿圖也用 050 的 VIO 位置篩選找迴環（和外觀迴環合用時錯的邊變多，預設不用）
        p("loop_fallback_s", 6.0)      # close_loop 這麼久還沒成功就只用途中的迴環跑位姿圖；0 關閉
        p("loop_open_min_edges", 2)    # 只用途中迴環時至少要有幾條迴環邊
        p("rollback_s", 5.0)           # VIO 失效時丟掉這麼多秒內建立的關鍵幀（與 live_mapper 相同）
        p("anchor_settle_s", 1.0)      # 建圖圈重新錨定後這麼久不存關鍵幀、不累計距離（等 tf_bridge 套用新錨點，更新紀錄 084）
        # 導航關鍵幀：建圖圈只繞外圈，房間內部沒有關鍵幀，一般重新定位接受率很低（b7：12/95）。一次小而一致的修正被接受後
        # nav_kf_window_s 秒內定位可信（殘差 < 修正量），這段時間在離既有關鍵幀夠遠的地方補存（更新紀錄 022）
        p("nav_kf_window_s", 5.0)
        p("nav_kf_max_shift_m", 0.10)   # 0.05 m、1° 時 b10 每次只補存 1 個
        p("nav_kf_max_deg", 2.0)
        p("nav_kf_dist_m", 0.5)
        p("nav_kf_max", 60)
        g = lambda name: self.get_parameter(name).value
        self.cfg = {k: g(k) for k in ("keyframe_dist_m", "keyframe_angle_deg", "localize_period_s",
                                      "min_inliers", "max_correction_m", "max_correction_deg", "smoothing",
                                      "consistency_m", "consistency_deg", "budget_base_m", "narrow_budget_base_m", "narrow_window_m", "large_corr_m", "large_corr_min_inliers", "budget_per_m", "fresh_budget_per_m", "fresh_window_m",
                                      "keyframe_warmup_s", "global_period_s", "mv_relax_s", "anchor_votes", "anchor_window_s", "boot_window_s", "view_max_shift_m", "chain_min_sessions", "chain_max_spread_m", "chain_view_min_inliers", "chain_fallback_s", "fallback_views", "view_min_inliers", "mv_min_inliers",
                                      "scan_anchor", "scan_min_points", "scan_confirm_ratio", "scan_confirm_m", "scan_confirm_deg",
                                      "scan_reject_ratio", "scan_max_sigma_m", "scan_doubt_m", "scan_recover_shift_m", "scan_recover_deg",
                                      "scan_recover_min_drop", "scan_recover_n", "scan_recover_frames", "keyframe_dump", "map_save", "map_load", "scan_recover_min_points", "scan_recover_ratio",
                                      "scan_recover_edge", "scan_recover_min_turn_deg", "scan_recover_orb_veto_m", "loop_posegraph", "scan_recover_agree_m",
                                      "scan_recover_agree_deg",
                                      "mv_min_spread_deg", "boot_narrow_travel_m", "mv_max_rms_px", "mv_max_sigma_m", "mv_max_sigma_deg", "mv_narrow_max_sigma_m", "anchor_free_radius_m", "corr_free_radius_m",
                                      "loop_early_frac", "loop_max_m", "loop_max_frac", "loop_depth_edges", "loop_depth_edge_weight", "loop_depth_edge_min_inliers", "nav_kf_window_s", "nav_kf_max_shift_m",
                                      "loop_detect", "loop_top_k", "loop_min_gap_m", "loop_support_min", "loop_fallback_s",
                                      "loop_open_min_edges", "loop_edge_min_inliers", "loop_vio_gate", "anchor_settle_s", "lap_start_window_m", "lap_min_inliers",
                                      "nav_kf_max_deg", "nav_kf_dist_m", "nav_kf_max")}
        self.nav_kf_until = -1.0
        self.nav_kf_from = -math.inf   # 補存導航關鍵幀的時段起點（錨定後要等 tf_bridge 套用新錨點）
        self.settle_until = -math.inf  # 建圖圈重新錨定後，這個時間（影像時間戳）之前的深度不用（publish_anchor）
        self.global_mode = False
        self.loop_mode = False
        self.loop_votes: list[tuple[np.ndarray, float]] = []
        self.loop_started = None        # close_loop 開始的時間（影像時間戳），loop_fallback_s 用
        self.loop_fallback_done = False
        # 外觀迴環：(新的關鍵幀, 舊的關鍵幀, 新的在舊的座標系的平面位姿, 內點數)；用物件比對，回滾丟掉的關鍵幀自然不用
        self.loop_edges: list[tuple[Keyframe, Keyframe, np.ndarray, int]] = []
        self.global_stats: Counter[str] = Counter()
        self.local_reasons: Counter[str] = Counter()   # 一般重新定位每次的結果
        self.chain_views: list[tuple] = []   # 這串恢復（含連續重啟）每個視角：(VIO 段的 reset 時間, base 在 map 的 xy)
        self.views: list[tuple] = []   # 全域重新定位的視角：(時間, T_odom_cam, 地圖點, 像素, 單張錨點, 內點數, base 在 odom 的 xy)
        self.pending = None            # 上一次通過其他檢查、等待第二次確認的修正 (shift_xy, yaw)
        self.cumulative = np.zeros(3)  # 累計已發布的修正 (x, y, yaw)
        self.fresh = False             # 是否為 VIO 重啟、重新錨定之後
        self.anchor_narrow = False     # 目前的錨點是不是窄視角（方向差不足）接受的
        self.traveled = 0.0            # 建圖圈（含之後）走過的距離，關鍵幀與迴環修正的比例用；不因重新錨定歸零
        self.since_anchor = 0.0        # 上次錨定後走過的距離，累計修正上限用
        self.last_vio_xy = None
        self.first_depth_t = None
        # 最近 30 s 相機在 map 的位姿：建圖圈開頭（還沒有關鍵幀）就失效時，用失效前的位姿接續（更新紀錄 020）
        self.pose_hist: deque[tuple[float, np.ndarray]] = deque()
        self.fallback_pose = None
        self.global_since = None
        self.origin_done = False
        self.heading = HeadingPrior()
        self.yaw_hist: deque[tuple[float, float]] = deque()   # 這段 VIO 最近 15 s 的相機朝向（odom），朝向先驗用
        self.r_base_cam = None
        self.manual = self.get_parameter("recovery_motion").value == "manual"
        self.t_base_cam = None   # base → 相機（drifted_views 用相機位姿換算 base 位置）
        # 新的 VIO 從哪個時間戳開始有位姿。全域重新定位只能用這之後的影像：舊的 OpenVINS 收到結束訊號後還會再發幾筆位姿，
        # TF 也還留著舊的 odom，之前的影像查到的是舊 VIO（或內插到舊 VIO）的位姿（b21_s3：把舊 VIO 的偏航當成新 VIO 的起點，
        # 朝向先驗錯 134°，對的錨點全被拒絕，更新紀錄 024）
        self.reset_t = -math.inf
        self.vio_since = -math.inf
        self.last_odom_t = None
        self.rollback_s = g("rollback_s")
        self.camera_frame = g("camera_frame")
        self.orb = cv2.ORB_create(nfeatures=1000, fastThreshold=12)
        self.ratio_matcher = RatioMatcher(use_gpu=g("gpu_match"))
        self.get_logger().info(f"ORB 暴力比對：{'GPU' if self.ratio_matcher.gpu else 'CPU'}")
        self.keyframes: list[Keyframe] = []
        self.localizing = False
        self.intr = None
        self.images: dict[int, np.ndarray] = {}
        self.image_wait_ns = int(1e9 * g("image_wait_s"))
        self.pending_depth: dict[int, Image] = {}
        self.depth_stats = Counter()   # 每 20 s 記錄一次深度影像的去向（診斷重新定位實際嘗試頻率）
        self.depth_stats_t = None
        self.last_kf_pose = None
        self.last_try = -math.inf
        self.stats = {"attempts": 0, "accepted": 0, "rejected": 0, "inconsistent": 0, "over_budget": 0}
        self.tf_buffer = Buffer(cache_time=Duration(seconds=10.0))
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.pub = self.create_publisher(PoseStamped, "/reloc/correction", 10)
        self.anchor_pub = self.create_publisher(PoseStamped, "/reloc/anchor", 10)
        # latched：閉環腳本在呼叫 close_loop 之後才訂閱，結果可能早已發布
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.loop_pub = self.create_publisher(String, "/reloc/loop_closed", latched)
        self.laps_pub = self.create_publisher(Int32, "/reloc/laps", latched)   # 建圖圈繞了幾圈（外觀回到出發點，112）
        # 迴環修正後的建圖路線（關鍵幀相機位置，map 座標，116）：補死角只選路線圍起來的範圍或路線附近的視點
        self.lap_path_pub = self.create_publisher(PathMsg, "/reloc/lap_path", latched)
        self.laps, self.last_lap_traveled = 0, None
        if self.cfg["loop_detect"] and self.cfg["loop_posegraph"]:
            self.laps_pub.publish(Int32(data=0))   # 有在計圈才發 0；網頁收不到就不顯示圈數
        self.create_service(Trigger, "~/close_loop", self.on_close_loop)
        self.create_subscription(Empty, "/vio_guard/reset", self.on_reset, 10)
        self.create_subscription(Odometry, "/slam/odom", self.on_odom, 200)
        self.create_subscription(CameraInfo, g("camera_info_topic"), self.on_info, 10)
        self.create_subscription(Image, g("image_topic"), self.on_image, qos_profile_sensor_data)
        self.create_subscription(Image, g("depth_topic"), self.on_depth, qos_profile_sensor_data)
        self.create_service(SetBool, "~/localize", self.on_localize)
        self.create_service(Trigger, "~/restart_mapping", self.on_restart_mapping)
        self.map = None
        self.create_subscription(OccupancyGrid, "/map", self.on_map, latched)
        self.scan_params = ScanMatchParams()
        self.lap_field = None      # 建圖圈地圖的 likelihood field（進入定位模式時建立）
        self.global_depth = None   # 全域重新定位用的這張深度
        self.scan_prior_xy = None  # 掃描恢復的初始位置：導航中失效前 base 在 map 的位置
        self.scan_anchors: list[np.ndarray] = []
        self.scan_headings: list[float] = []
        self.recover_pts: list[np.ndarray] = []   # 掃描恢復累積的障礙點（這段 VIO 的 odom 座標）
        self.boot_unanchored = False   # 載入地圖包開機、還沒錨定過（第一次 reset 沒有失效前的位姿可參考）
        if self.cfg["map_load"]:
            self.load_map_package(self.cfg["map_load"])

    def load_map_package(self, path: str) -> None:
        import pickle
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.keyframes = [Keyframe(**d) for d in data["keyframes"]]
        self.localizing = True
        self.boot_unanchored = True
        self.boot_localizing = True     # 載入後還沒錨定過（第一次恢復之後也算，直到發布第一個錨點）
        self.get_logger().info(f"載入地圖包 {path}：關鍵幀 {len(self.keyframes)} 個，定位模式，等開機恢復觸發全域重新定位")
        self.publish_lap_path()   # 140：載入地圖後的自動補掃靠這條路線限制範圍

    def publish_lap_path(self) -> None:
        path = PathMsg()
        path.header.frame_id = "map"
        path.header.stamp = self.get_clock().now().to_msg()
        for kf in self.keyframes:
            if kf.nav:
                continue
            ps = PoseStamped()
            ps.header.frame_id = "map"
            ps.pose.position.x, ps.pose.position.y = float(kf.t_map_cam[0, 3]), float(kf.t_map_cam[1, 3])
            ps.pose.orientation.w = 1.0
            path.poses.append(ps)
        self.lap_path_pub.publish(path)
        self.get_logger().info(f"建圖路線：{len(path.poses)} 個關鍵幀位置發到 /reloc/lap_path")

    def save_map_package(self, path: str) -> None:
        import pickle
        kfs = [dataclasses.asdict(kf) for kf in self.keyframes if not kf.nav]
        try:
            with open(path, "wb") as f:
                pickle.dump({"keyframes": kfs, "intr": self.intr, "version": 1}, f)
            self.get_logger().info(f"地圖包：關鍵幀 {len(kfs)} 個存到 {path}")
        except OSError as e:
            self.get_logger().error(f"地圖包存不了 {path}：{e}")

    def build_lap_field(self) -> None:
        grid, origin, res = self.map
        self.lap_field = LikelihoodField(grid == 100, GridSpec(res, origin, (grid.shape[1], grid.shape[0])),
                                         self.scan_params.sigma, grid != -1)
        self.get_logger().info(f"掃描確認錨點：建圖圈 occupied {int((grid == 100).sum())} 格")

    def on_map(self, msg: OccupancyGrid) -> None:
        self.map = (np.array(msg.data, np.int8).reshape(msg.info.height, msg.info.width),
                    (msg.info.origin.position.x, msg.info.origin.position.y), msg.info.resolution)
        if self.cfg["map_load"] and self.lap_field is None and self.cfg["scan_anchor"]:
            self.build_lap_field()   # 載入的地圖（live_mapper map_load）就是建圖圈的結果

    def on_close_loop(self, _request, response):
        self.loop_mode, self.loop_votes = True, []
        self.loop_started, self.loop_fallback_done = None, False
        response.success = True
        response.message = f"開始迴環修正（關鍵幀 {len(self.keyframes)} 個，建圖圈 {self.traveled:.1f} m）"
        self.get_logger().info(response.message)
        return response

    def on_restart_mapping(self, _request, response):
        """暖機繞完、迴環修正後重新開始建圖：只留起點關鍵幀，走過的距離歸零（更新紀錄 023）。"""
        n = len(self.keyframes)
        self.keyframes = [kf for kf in self.keyframes if kf.origin]
        self.loop_edges = []
        for kf in self.keyframes:
            kf.traveled = 0.0
        self.traveled = 0.0
        self.last_kf_pose = None
        self.last_vio_xy = None
        self.loop_mode, self.loop_votes = False, []
        self.cumulative[:] = 0.0
        response.success = True
        response.message = f"重新開始建圖：關鍵幀 {n} → {len(self.keyframes)} 個"
        self.get_logger().info(response.message)
        return response

    def on_localize(self, request, response):
        self.loop_mode = False
        self.localizing = bool(request.data)
        if self.localizing and self.cfg["scan_anchor"] and self.map is not None:
            # 這時 /map 是建圖圈（迴環重建後）的結果；之後導航中補畫的格子不用（見 mapping/scan_match.py）
            self.build_lap_field()
        if self.localizing and self.cfg["map_save"]:
            self.save_map_package(self.cfg["map_save"])
        if self.localizing:
            self.publish_lap_path()
        response.success = True
        response.message = f"{'定位' if self.localizing else '建圖'}模式，關鍵幀 {len(self.keyframes)} 個"
        self.get_logger().info(response.message)
        return response

    def on_odom(self, msg: Odometry) -> None:
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.r_base_cam is None:
            try:
                self.t_base_cam = transform_to_matrix(
                    self.tf_buffer.lookup_transform(msg.child_frame_id, self.camera_frame, Time()))
                self.r_base_cam = self.t_base_cam[:3, :3]
            except TransformException:
                pass
        yaw = None
        if self.r_base_cam is not None:
            r = quat_to_matrix(msg.pose.pose.orientation) @ self.r_base_cam
            yaw = math.atan2(r[1, 2], r[0, 2])   # 同 cam_heading
        if math.isinf(self.vio_since) and starts_new_vio(self.last_odom_t, t, self.reset_t):
            self.vio_since = t
            self.heading.new_session(yaw, t - self.last_odom_t if self.last_odom_t is not None else math.inf)
            self.yaw_hist.clear()
        self.last_odom_t = t
        if yaw is not None:
            self.heading.update(yaw)
            self.yaw_hist.append((t, yaw))
            while self.yaw_hist and t - self.yaw_hist[0][0] > 15.0:
                self.yaw_hist.popleft()

    def on_reset(self, _msg: Empty) -> None:
        now_s = self.get_clock().now().nanoseconds * 1e-9
        chained = self.global_mode
        # 朝向先驗（HeadingPrior）：失效前 1 s 的地圖朝向，與同一時刻舊 VIO 的朝向對應，之後轉的角度由 odom 累加
        trusted = None
        boot = self.boot_unanchored
        if not self.global_mode and not boot:
            entry = next(((t, pose) for t, pose in reversed(self.pose_hist) if t <= now_s - 1.0), None)
            ref = trusted_pose(self.yaw_hist, entry[0]) if entry is not None else None
            trusted = (cam_heading(entry[1]), ref) if ref is not None else None
        self.heading.reset(trusted, chained=self.global_mode, waiting=math.isinf(self.vio_since))
        self.reset_t, self.vio_since = now_s, math.inf
        if not self.global_mode:   # 連續重啟（120 s 沒錨定）時從第一次失效起算
            self.global_since = now_s
            self.chain_views = []
        self.global_mode = True
        self.global_stats = Counter()
        self.views = []
        self.pending = None
        self.last_vio_xy = None
        if not self.localizing:   # 建圖圈中：失效前幾秒建立的關鍵幀位姿是錯的
            n = len(self.keyframes)
            cutoff = self.get_clock().now().nanoseconds * 1e-9 - self.rollback_s
            self.keyframes, self.traveled = rollback_keyframes(self.keyframes, cutoff)
            # 截止前沒有位姿（建圖圈剛開始就失效）時用最早的一筆，不要讓接續失效、等滿 120 s（b31_s3，更新紀錄 037）。
            # 連續重啟時保留第一次失效算出的：恢復期間 pose_hist 不更新，這時再算會拿到失效前最後一筆、VIO 已經在發散的位姿（更新紀錄 040）
            if not chained or self.fallback_pose is None:
                self.fallback_pose = trusted_pose(self.pose_hist, cutoff)
                if self.fallback_pose is None and self.pose_hist:
                    self.fallback_pose = self.pose_hist[0][1]
            self.last_kf_pose = None
            # 重新錨定後的位姿和保留的關鍵幀在同一個 map 座標：距離從最後一個關鍵幀接著算
            self.last_vio_xy = self.keyframes[-1].t_map_cam[:2, 3].copy() if self.keyframes else None
            self.lap_break_pending = True   # 下一個關鍵幀標 after_recovery（092）
            self.get_logger().warn(f"建圖圈中 VIO 失效：丟掉 {n - len(self.keyframes)} 個關鍵幀，"
                                   f"建圖圈距離退回 {self.traveled:.1f} m")
        self.scan_anchors, self.scan_headings = [], []
        self.recover_pts = []   # 新的 VIO 是新的 odom 座標，舊的累積點不能用
        if boot:
            # 載入地圖包開機的第一次恢復：錨定前的 map 位姿是 tf_bridge 隨便給的出發點，不能當朝向先驗、掃描初值或接續
            self.boot_unanchored = False
            self.fallback_pose = None
            self.scan_prior_xy = None
            # vio_guard 開機定位不重啟 OpenVINS（100）：odom 連續、沒有「新 VIO 第一筆」的間隔，現在的 VIO 就能用
            self.vio_since = -math.inf
            self.get_logger().info("開機定位：沒有失效前的位姿可參考，只靠比對載入的關鍵幀錨定")
            return
        if self.localizing and not chained and self.pose_hist and self.t_base_cam is not None:
            # 連續重啟時保留第一次失效的：恢復期間車子停著或原地轉，pose_hist 也不再更新
            self.scan_prior_xy = (self.pose_hist[-1][1] @ np.linalg.inv(self.t_base_cam))[:2, 3].copy()
        if self.localizing:   # 導航中：失效前幾秒補存的導航關鍵幀位姿是錯的
            cutoff = self.get_clock().now().nanoseconds * 1e-9 - self.rollback_s
            n = len(self.keyframes)
            self.keyframes = [kf for kf in self.keyframes if not (kf.nav and kf.stamp >= cutoff)]
            if len(self.keyframes) < n:
                self.get_logger().warn(f"丟掉失效前 {self.rollback_s:.0f} 秒內的 {n - len(self.keyframes)} 個導航關鍵幀")
            self.nav_kf_until = -1.0
        self.get_logger().warn("VIO 重啟：進入全域重新定位模式")

    def odom_camera(self, stamp) -> np.ndarray | None:
        try:
            tf = self.tf_buffer.lookup_transform("odom", self.camera_frame, Time.from_msg(stamp), Duration(seconds=0.2))
        except TransformException:
            return None
        return transform_to_matrix(tf)

    def global_localize(self, gray, stamp) -> str:
        """比對全部關鍵幀，求 map 座標下的相機位姿，換算成 map → odom 錨點。回傳這次的結果（記錄用）。"""
        if stamp.sec + stamp.nanosec * 1e-9 < self.vio_since:
            return "等待 VIO 位姿"   # 新的 VIO 還沒有位姿，這張影像的 TF 是舊的 VIO（見 vio_since）
        # 只有起點關鍵幀（其他都被回滾了）時，30 s 還對不上就接續。有其他關鍵幀時不要接續：接續的位姿是回滾前的，
        # 車子之後又開了幾秒，位置與朝向都會錯（b18_s3：重新定位需要 31 s，30 s 時先用了接續的位姿，整張地圖偏掉，更新紀錄 024）
        only_origin = all(kf.origin for kf in self.keyframes)
        # 已經收集到足夠的視角時不接續：30 s 起方向差的要求會放寬（有朝向先驗時），先讓多視角解決定。b27_s77：對著起點關鍵幀的
        # 單張錨點一直一致（和真值反推差 0.01–0.04 m），但方向差 34° 不到 45°，30 s 一到就被接續搶先，接續的位置差 1.38 m（更新紀錄 031）。
        # 只算視窗內的視角：之後一直對不上的話，舊視角過期，照樣接續
        t_now = stamp.sec + stamp.nanosec * 1e-9
        # 有其他關鍵幀但這串恢復已經很久（chain_fallback_s，約三次逾時重啟，038 跨段一致也來不及）還錨定不了時也接續：
        # b32_s3、b34_s3 建圖圈中途失效，看得到的關鍵幀太少，一直重啟到整次逾時（更新紀錄 040）。接續的誤差約為截止後走的距離，
        # 之後由對舊關鍵幀的局部修正慢慢拉回，比整次失敗好
        stuck = (not self.localizing and self.global_since is not None
                 and t_now - self.global_since > (30.0 if only_origin else self.cfg["chain_fallback_s"]))
        if stuck and self.fallback_pose is not None and self.views:
            # 接續之前先用這段 VIO 收集到的所有視角試一次多視角解：多視角解原本只在加入新視角時才算，30 s 放寬生效後
            # 掃描轉到別的方向、一直沒有新視角，就輪不到它（b29_s3：861–870 s 四個視角和真值反推差 0.06 m，方向差 42°，
            # 900 s 時已超出 30 s 視窗、改用接續，差 0.35 m，更新紀錄 035）。同一段 VIO 的舊視角仍可用：
            # 漂移的視角已丟掉（028），原地轉時 VIO 也不再漂（034）
            t_odom_cam = self.odom_camera(stamp)
            if t_odom_cam is not None:
                res = self.solve_views(self.views, t_odom_cam, stamp, t_now, self.heading.predict(cam_heading(t_odom_cam)))
                if res == "發布錨點":
                    return "發布錨點（接續前用全部視角）"
        enough_views = sum(v[5] for v in self.views if t_now - v[0] <= self.view_window_s()) >= self.cfg["mv_min_inliers"]
        if not self.keyframes or (stuck and not enough_views and self.fallback_pose is not None):
            # 建圖圈開頭（關鍵幀暖機中，或只有起點關鍵幀、離起點已遠）就失效：沒有東西可以比對，只能用失效前的位姿接續，否則會一直重啟
            # （b1_cam2：純相機第 15 秒失效，之後 120 s 一次重啟了 13 次）。誤差約為最後 rollback_s 秒內走的距離。
            if self.fallback_pose is None:
                return "沒有關鍵幀"
            t_odom_cam = self.odom_camera(stamp)
            if t_odom_cam is None:
                return "等待 VIO 位姿"
            predicted = self.heading.predict(cam_heading(t_odom_cam))
            xy, yaw = fallback_anchor(self.fallback_pose, t_odom_cam, self.t_base_cam, predicted)
            if self.cfg["fallback_views"]:
                base_now = (t_odom_cam @ np.linalg.inv(self.t_base_cam) if self.t_base_cam is not None else t_odom_cam)[:2, 3]
                vf = view_fallback(self.views, base_now, None if self.manual else self.cfg["view_max_shift_m"],
                                   self.cfg["chain_max_spread_m"], self.cfg["consistency_deg"],
                                   yaw if predicted is not None else None)
                if vf is not None:
                    vxy, vyaw, k, n = vf
                    # 朝向先驗（陀螺儀推算，準）和單張錨點的朝向差太多時不用，照舊接續
                    off = (angle_diff_deg(cam_heading(se3(rot_z(vyaw), (vxy[0], vxy[1], 0.0)) @ t_odom_cam), predicted)
                           if predicted is not None else 0.0)
                    if off <= 10.0:
                        self.get_logger().warn(
                            f"沒有關鍵幀可比對：改用這段 VIO 一致的 {k} 個 ORB 單張錨點（{n} 點）({vxy[0]:.2f}, {vxy[1]:.2f}, "
                            f"{math.degrees(vyaw):.1f}°)，失效前的位姿接續會是 ({xy[0]:.2f}, {xy[1]:.2f})、差 {math.hypot(*(vxy - xy)):.2f} m")
                        self.fallback_pose = None
                        self.publish_anchor(vxy, vyaw, stamp, narrow=True)
                        return "沒有關鍵幀，用單張錨點"
                    self.get_logger().info(f"單張錨點的朝向和推算的差 {off:.0f}°，不用，照舊接續")
            self.get_logger().warn("沒有關鍵幀可比對：用 VIO 開始發散前的位姿接續"
                                   + ("（朝向用朝向先驗）" if predicted is not None else "（沒有朝向先驗，假設沒轉）"))
            self.fallback_pose = None
            self.publish_anchor(xy, yaw, stamp)
            return "沒有關鍵幀，用失效前的位姿"
        t_odom_cam = self.odom_camera(stamp)
        if t_odom_cam is None:
            return "等待 VIO 位姿"   # 新的 VIO 還沒初始化
        predicted = self.heading.predict(cam_heading(t_odom_cam))
        if self.localizing and self.cfg["scan_anchor"] and predicted is not None:
            res = self.scan_recover(t_odom_cam, predicted, stamp)
            if res is not None:
                return res
        kps, desc = self.orb.detectAndCompute(gray, None)
        if desc is None:
            return "沒有特徵點"
        # 導航關鍵幀的位姿帶有導航時的定位誤差，一開始不用來求絕對錨點；60 s 還錨定不了就加進來：房間內部只有它們
        # 對得上（b17cs15_s57：強制失效後掃描一整圈仍「PnP 內點太少」，連續 11 次重啟，更新紀錄 024）
        now = stamp.sec + stamp.nanosec * 1e-9
        use_nav = self.global_since is not None and now - self.global_since > 60.0
        cands = [kf for kf in self.keyframes if not (kf.nav and not use_nav)]
        scored = sorted(self.keyframe_matches(kps, desc, cands), key=lambda x: -x[2])
        obj = np.concatenate([o for o, _, _ in scored[:4]]) if scored else np.zeros((0, 3))
        img = np.concatenate([i for _, i, _ in scored[:4]]) if scored else np.zeros((0, 2))
        if len(obj) < self.cfg["min_inliers"]:
            return "匹配太少"
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(obj, img, self.intr, None, reprojectionError=3.0,
                                                     iterationsCount=300, confidence=0.99, flags=cv2.SOLVEPNP_EPNP)
        # 逾時重啟過的恢復，放寬單一視角的內點門檻：b33_s3 建圖圈 9.2 m 處 13 段 VIO 只有 3 段湊到 ≥ 20 內點的視角（22–27），
        # 其餘都是「PnP 內點太少」，靠 038 等了 27 分鐘。內點少的錯誤錨點由跨段一致（038）與多視角解的檢查擋下（更新紀錄 038）
        min_inl = (self.cfg["chain_view_min_inliers"] if self.global_since is not None and now - self.global_since > 120.0
                   else self.cfg["view_min_inliers"])
        if not ok or inliers is None or len(inliers) < min_inl:
            return "PnP 內點太少"
        idx = inliers[:, 0]
        r, _ = cv2.Rodrigues(rvec)
        t_map_cam = np.linalg.inv(se3(r, tvec[:, 0]))
        anchor = t_map_cam @ np.linalg.inv(t_odom_cam)
        if not plausible_anchor(anchor):
            # 12-08 實車有 2 次，原因不明：記下傾角、高度、平移（093）
            tilt = math.degrees(math.acos(float(np.clip(anchor[2, 2], -1.0, 1.0)))) if np.all(np.isfinite(anchor)) else float("nan")
            self.get_logger().info(f"單張錨點不合理：內點 {len(inliers)}、傾角 {tilt:.1f}°、z {anchor[2, 3]:.2f} m、"
                                   f"xy ({anchor[0, 3]:.2f}, {anchor[1, 3]:.2f})")
            return "單張錨點不合理"
        anchor4 = se3(rot_z(yaw_of(anchor[:3, :3])), (anchor[0, 3], anchor[1, 3], 0.0))
        now = stamp.sec + stamp.nanosec * 1e-9
        self.views = [v for v in self.views if now - v[0] <= self.view_window_s()]
        base_xy = (t_odom_cam @ np.linalg.inv(self.t_base_cam) if self.t_base_cam is not None else t_odom_cam)[:2, 3]
        drop = [] if self.manual else drifted_views([v[6] for v in self.views], base_xy, self.cfg["view_max_shift_m"])
        if drop:
            self.get_logger().warn(f"車子沒有平移，VIO 的位置卻和 {len(drop)} 個舊視角差超過 {self.cfg['view_max_shift_m']:.2f} m："
                                   "VIO 在漂，丟掉這些視角")
            self.views = [v for i, v in enumerate(self.views) if i not in drop]
        self.views.append((now, t_odom_cam, obj[idx], img[idx], anchor, len(idx), base_xy))
        total = sum(v[5] for v in self.views)
        heads = np.array([math.atan2(v[1][1, 2], v[1][0, 2]) for v in self.views])   # 光軸在 odom 的水平方向
        spread = max((abs(math.degrees(math.atan2(math.sin(a - b), math.cos(a - b)))) for a in heads for b in heads), default=0.0)
        self.get_logger().info(f"全域重新定位：這個視角內點 {len(idx)}、單張錨點 ({anchor4[0, 3]:.2f}, {anchor4[1, 3]:.2f}, "
                               f"{np.degrees(yaw_of(anchor4[:3, :3])):.1f}°)；累積 {len(self.views)} 個視角、{total} 點、方向差 {spread:.0f}°")
        res = self.solve_views(self.views, t_odom_cam, stamp, now, predicted)
        if res == "發布錨點":
            return res
        # 連續重啟時每段 VIO 常常只對得上一個方向（掃描一圈只有一步看得到關鍵幀）、湊不到多視角，視角又在重啟時清空，
        # 會無限重啟（b32_s3：建圖圈 9.5 m 處連續 120 s 逾時 8 次，三段的單張錨點 base 都在 (2.37–2.44, 2.31–2.36)）。
        # 車子這段時間沒有平移，跨段的單張錨點一致就是互相驗證（更新紀錄 038）
        base_map = (t_map_cam @ np.linalg.inv(self.t_base_cam) if self.t_base_cam is not None else t_map_cam)[:2, 3]
        self.chain_views.append((self.reset_t, (float(base_map[0]), float(base_map[1]))))
        if sessions_agree(self.chain_views, self.cfg["chain_min_sessions"], self.cfg["chain_max_spread_m"]):
            if predicted is not None and angle_diff_deg(cam_heading(t_map_cam), predicted) > 15.0:
                self.get_logger().info(f"跨段單張錨點一致，但朝向和推算的差 {angle_diff_deg(cam_heading(t_map_cam), predicted):.0f}°，不接受")
                return res
            self.get_logger().info(f"{len(set(s for s, _ in self.chain_views))} 段 VIO 的單張錨點都在 "
                                   f"{self.cfg['chain_max_spread_m']:.2f} m 內，接受最新的（窄視角）")
            self.publish_anchor(anchor4[:2, 3], yaw_of(anchor4[:3, :3]), stamp, narrow=True)
            return "發布錨點（跨段單張一致）"
        return res

    def solve_views(self, views: list, t_odom_cam: np.ndarray, stamp, now: float, predicted: float | None) -> str:
        """用累積的視角解多視角錨點，通過檢查就發布。回傳這次的結果（記錄用）。"""
        # 151：只用說法一致的視角（開機定位的視角保留久、混到認錯的）；159：實車 VIO 失效後的重新定位也一樣
        if (getattr(self, "boot_localizing", False) or getattr(self, "manual", False)) and views:
            views = consistent_views(views, t_odom_cam)
        total = sum(v[5] for v in views)
        heads = np.array([math.atan2(v[1][1, 2], v[1][0, 2]) for v in views])   # 光軸在 odom 的水平方向
        spread = max((abs(math.degrees(math.atan2(math.sin(a - b), math.cos(a - b)))) for a in heads for b in heads), default=0.0)
        # 方向差的要求是為了讓朝向可觀；有朝向先驗、30 s 還沒錨定時（例如車子貼著障礙物、vio_guard 不掃描）放寬，
        # 改由朝向先驗把關（容許 10°）。否則不能轉的時候永遠湊不到 45°（b20_s3：離障礙物 0.26 m，連續重啟，更新紀錄 024）
        has_prior = predicted is not None
        relaxed = has_prior and self.global_since is not None and now - self.global_since > self.cfg["mv_relax_s"]
        boot_relax = (not has_prior and getattr(self, "boot_localizing", False) and self.global_since is not None
                      and now - self.global_since > self.cfg["mv_relax_s"]
                      and view_travel([v[6] for v in views]) >= self.cfg["boot_narrow_travel_m"])
        relaxed = relaxed or boot_relax
        if total < self.cfg["mv_min_inliers"] or (spread < self.cfg["mv_min_spread_deg"] and not relaxed):
            return "收集視角"
        narrow = spread < self.cfg["mv_min_spread_deg"]
        best = sorted(views, key=lambda v: -v[5])[:3]
        try:
            full, n_inl, rms, sigma = multiview_anchor([(v[1], v[2], v[3]) for v in views], self.intr,
                                                       [v[4] for v in best])
        except Exception as e:   # 求解失敗不能讓節點結束，否則之後再也無法重新錨定
            self.get_logger().warn(f"多視角求解失敗：{e!r}，丟掉累積的視角")
            self.views = []
            return "多視角求解失敗"
        est = se3(rot_z(yaw_of(full[:3, :3])), (full[0, 3], full[1, 3], 0.0))
        t_map_cam_now = full @ t_odom_cam
        blocked = self.map is not None and occupied_near(self.map[0], self.map[1], self.map[2], t_map_cam_now[:2, 3],
                                                         self.cfg["anchor_free_radius_m"])
        sig_m, sig_deg = max(sigma[0], sigma[1]), math.degrees(sigma[2])
        verdict = (f"多視角錨點 ({est[0, 3]:.2f}, {est[1, 3]:.2f}, {np.degrees(yaw_of(est[:3, :3])):.1f}°)："
                   f"內點 {n_inl}/{total}、RMS {rms:.2f} px、標準差 {sig_m:.3f} m / {sig_deg:.2f}°")
        uncertain = mv_uncertain(sig_m, sig_deg, narrow, self.cfg)
        scan = self.scan_check(t_map_cam_now)
        if scan is not None:
            verdict += f"；{scan[1]}"
            if self.cfg["scan_anchor"] == 2:
                if scan[0] == "不符":
                    self.get_logger().info(f"{verdict}，深度和地圖不符，不接受")
                    return "深度不符"
                if scan_doubtful(scan[2], scan[0], self.cfg):
                    self.get_logger().info(f"{verdict}，深度建議修正 {scan[2].shift:.2f} m，存疑，繼續收集")
                    return "深度存疑"
                if scan[0] == "符合" and uncertain and not mv_uncertain(sig_m, sig_deg, False, self.cfg) \
                        and sig_m <= self.cfg["scan_max_sigma_m"]:
                    uncertain = False
                    verdict += "（深度符合，放寬標準差上限）"
        if narrow and boot_relax and (scan is None or scan[0] != "符合"):
            self.get_logger().info(f"{verdict}，開機定位窄視角要深度和地圖符合，繼續收集")
            return "開機窄視角待確認"
        # 朝向先驗（見 on_reset）：b18c_s33 兩組視角都解出同一個錨點、位置對但朝向錯 94°，兩組確認擋不住
        if has_prior:
            off = angle_diff_deg(cam_heading(full @ t_odom_cam), predicted)
            if off > (10.0 if narrow else 30.0):
                self.get_logger().info(f"{verdict}，朝向和失效前推算的 {math.degrees(predicted):.0f}° 差 {off:.0f}°，不接受")
                return "朝向不符"
        reasons = mv_fail_reasons(n_inl, total, rms, blocked, uncertain, self.cfg)
        if reasons:
            self.get_logger().info(f"{verdict}，{'、'.join(reasons)}，繼續收集")
            return "多視角不一致"
        self.get_logger().info(verdict + "，接受")
        self.publish_anchor(est[:2, 3], yaw_of(est[:3, :3]), stamp, narrow=narrow, nav_kf=not narrow)
        return "發布錨點"

    def scan_check(self, t_map_cam: np.ndarray):
        """用這張深度在候選位姿上和建圖圈地圖比對；回傳 (結論, 記錄用文字, 比對結果或 None) 或 None（沒開或沒有資料）。"""
        if not self.cfg["scan_anchor"] or self.lap_field is None or self.global_depth is None:
            return None
        depth, intr = self.global_depth, (self.intr[0, 0], self.intr[1, 1], self.intr[0, 2], self.intr[1, 2])
        pts = scan_points(depth, intr, t_map_cam, self.scan_params)
        pts = self.lap_field.observed(pts)
        r = match(self.lap_field, pts, t_map_cam[:2, 3], self.scan_params) if len(pts) >= 15 else None
        v = scan_verdict(r, self.cfg)
        if r is None:
            return v, f"深度 {len(pts)} 點，{v}", None
        return v, (f"深度修正 ({r.dx:+.2f}, {r.dy:+.2f}, {math.degrees(r.dyaw):+.1f}°)、內點 {r.inliers}/{r.points}"
                   f"（{r.ratio:.2f}）、尖度 {r.min_drop:.2f}，{v}"), r

    def scan_recover(self, t_odom_cam: np.ndarray, predicted: float, stamp) -> str | None:
        """掃描恢復：初始錨點附近用深度和地圖比對；連續 scan_recover_n 次一致就發布錨點（scan_anchor 2）或只記錄（1）。
        回傳 "掃描錨點" 表示已發布，None 表示這張繼續做 ORB 全域重新定位。"""
        if self.lap_field is None or self.scan_prior_xy is None or self.t_base_cam is None or self.global_depth is None:
            return None
        cand = scan_anchor_candidate(self.scan_prior_xy, t_odom_cam, self.t_base_cam, predicted)
        intr = (self.intr[0, 0], self.intr[1, 1], self.intr[0, 2], self.intr[1, 2])
        # 累積這段 VIO 最近幾張深度的障礙點（odom 座標）：恢復時車子停著或原地轉，新 VIO 短時間內一致，幾張合起來接近一圈。
        # 單張視角約 69°，常只看到一面牆（b41_s33 強制失效：內點全對但尖度 0.00–0.01，沿牆滑 0.6 m）或幾乎沒有點
        # （b41_s33 第 3 次失效：120 s 內沒有一張點數夠）
        self.recover_pts = (self.recover_pts + [scan_points(self.global_depth, intr, t_odom_cam, self.scan_params)])[
            -self.cfg["scan_recover_frames"]:]
        acc = np.vstack(self.recover_pts)
        if len(acc):
            _, keep = np.unique(np.floor(acc / self.scan_params.voxel).astype(np.int64), axis=0, return_index=True)
            acc = acc[keep]
        pts = self.lap_field.observed(acc @ cand[:2, :2].T + cand[:2, 3])
        if len(pts) < self.cfg["scan_min_points"]:
            self.get_logger().info(f"掃描恢復：累積 {len(self.recover_pts)} 張、落在地圖看過的格子上 {len(pts)} 點，不夠")
            return None
        params = dataclasses.replace(self.scan_params, max_shift=self.cfg["scan_recover_shift_m"],
                                     max_deg=self.cfg["scan_recover_deg"])
        center = (cand @ t_odom_cam @ np.linalg.inv(self.t_base_cam))[:2, 3]
        r = match(self.lap_field, pts, center, params)
        if r is None:
            return None
        # 錨點是整個位姿，要求比一般修正嚴（更新紀錄 052）：b53_s11 點數 40–45、比例 0.73–0.78、修正 −0.57 m（搜尋範圍 ±0.6 m 的邊上）
        # 的錨點錯 0.61 m；同時 ORB 單張錨點在真值附近
        ok = (r.points >= self.cfg["scan_recover_min_points"] and r.ratio >= self.cfg["scan_recover_ratio"]
              and r.min_drop >= self.cfg["scan_recover_min_drop"]
              and r.shift <= self.cfg["scan_recover_edge"] * self.cfg["scan_recover_shift_m"])
        anchor = correction_matrix(r, center) @ cand
        ax, ay, ayaw = anchor[0, 3], anchor[1, 3], yaw_of(anchor[:3, :3])
        self.get_logger().info(f"掃描恢復：錨點 ({ax:.2f}, {ay:.2f}, {math.degrees(ayaw):.1f}°)、深度修正 ({r.dx:+.2f}, {r.dy:+.2f}, "
                               f"{math.degrees(r.dyaw):+.1f}°)、內點 {r.inliers}/{r.points}（{r.ratio:.2f}）、尖度 {r.min_drop:.2f}"
                               f"，{'通過' if ok else '不通過'}")
        if not ok:
            return None
        self.scan_anchors = (self.scan_anchors + [anchor])[-self.cfg["scan_recover_n"]:]
        self.scan_headings = (self.scan_headings + [cam_heading(t_odom_cam)])[-self.cfg["scan_recover_n"]:]
        if len(self.scan_anchors) < self.cfg["scan_recover_n"]:
            return None
        # 一致要來自不同的視角：每 0.5 s 試一次時，車子停著的那幾張是同一份資料，三次一模一樣不算三個證據（b53_s11）
        h = np.array(self.scan_headings)
        spread = max(angle_diff_deg(a, b) for a in h for b in h)
        if spread < self.cfg["scan_recover_min_turn_deg"]:
            return None
        xs = np.array([[a[0, 3], a[1, 3]] for a in self.scan_anchors])
        yaws = np.array([yaw_of(a[:3, :3]) for a in self.scan_anchors])
        dyaws = np.degrees(np.angle(np.exp(1j * (yaws - yaws[-1]))))
        if (np.linalg.norm(xs - xs.mean(axis=0), axis=1).max() > self.cfg["scan_recover_agree_m"] / 2
                or np.abs(dyaws).max() > self.cfg["scan_recover_agree_deg"]):
            return None
        yaw = float(yaws[-1] + np.radians(dyaws.mean()))
        orb = self.orb_view_cluster()
        if orb is not None and np.hypot(*(xs.mean(axis=0) - orb)) > self.cfg["scan_recover_orb_veto_m"]:
            self.get_logger().info(f"掃描恢復錨點 ({xs[:, 0].mean():.2f}, {xs[:, 1].mean():.2f}) 和一致的 ORB 單張錨點 "
                                   f"({orb[0]:.2f}, {orb[1]:.2f}) 差 {np.hypot(*(xs.mean(axis=0) - orb)):.2f} m，不發布")
            self.scan_anchors, self.scan_headings = [], []
            return None
        if self.cfg["scan_anchor"] != 2:
            self.get_logger().info(f"掃描恢復錨點（只記錄）：({xs[:, 0].mean():.2f}, {xs[:, 1].mean():.2f}, {math.degrees(yaw):.1f}°)")
            self.scan_anchors = []
            return None
        self.get_logger().info(f"掃描恢復錨點：連續 {len(xs)} 次一致，發布")
        # narrow：位置只靠深度，之後的一般修正用較大的上限，錯了修得回來
        self.publish_anchor(xs.mean(axis=0), yaw, stamp, narrow=True)
        self.scan_anchors, self.scan_headings = [], []
        return "掃描錨點"

    def orb_view_cluster(self):
        """這段 VIO 最近的 ORB 單張錨點（map → odom 的平移）至少 3 個、彼此差不到 0.15 m 時回傳中位數，否則 None。"""
        if len(self.views) < 3:
            return None
        xy = np.array([[v[4][0, 3], v[4][1, 3]] for v in self.views[-5:]])
        med = np.median(xy, axis=0)
        close = np.linalg.norm(xy - med, axis=1) <= 0.15
        return med if close.sum() >= 3 else None

    def view_window_s(self) -> float:
        """全域重新定位的視角保留幾秒：載入地圖後第一次錨定前用 boot_window_s。"""
        return self.cfg["boot_window_s" if getattr(self, "boot_localizing", False) else "anchor_window_s"]

    def publish_anchor(self, xy, yaw: float, stamp, narrow: bool = False, nav_kf: bool = False) -> None:
        """nav_kf：導航中、方向差足夠的多視角錨點，錨定後馬上補存導航關鍵幀。原本要等「小而一致的修正被接受」，
        錨定後如果一般重新定位一直給不出對的修正（房間內部只看得到建圖圈外圍遠處的關鍵幀），就一個也存不到：
        b28_s57 錨點差 0.05 m，之後一次修正都沒接受，定位慢慢偏 0.2–0.3 m、在窄縫卡住（更新紀錄 036）。
        窄視角的錨點可能沿視線方向錯 0.5 m、接續的錨點錯 0.3–1.4 m，都不用。"""
        self.boot_localizing = False
        msg = PoseStamped()
        msg.header.stamp, msg.header.frame_id = stamp, "map"
        msg.pose.position.x, msg.pose.position.y = float(xy[0]), float(xy[1])
        qx, qy, qz, qw = matrix_to_quat(rot_z(yaw))
        msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w = qx, qy, qz, qw
        self.anchor_pub.publish(msg)
        self.global_mode = False
        # 建圖圈：tf_bridge 收到錨點後，下一則 odom 才發新的 map → odom；這之前時間戳的影像查到的是舊錨點配新 VIO 的位姿。
        # 12-04 reg082_phone_b s21：錨定後第一張深度存成關鍵幀，位置差 5.7 m（0.2 s 後的下一個是對的），外觀迴環（081）
        # 把它和同一個地方的關鍵幀連起來，位姿圖把之後的關鍵幀整段移了 2.3 m（更新紀錄 084）。導航中的 nav_kf_from 也是等 1 s
        self.settle_until = (max(stamp.sec + stamp.nanosec * 1e-9, self.get_clock().now().nanoseconds * 1e-9)
                             + self.cfg["anchor_settle_s"])
        self.views = []
        self.cumulative[:] = 0.0
        self.since_anchor = 0.0
        self.fresh = True
        self.anchor_narrow = narrow
        if nav_kf and self.localizing:
            t = stamp.sec + stamp.nanosec * 1e-9
            self.nav_kf_from, self.nav_kf_until = t + 1.0, t + 1.0 + self.cfg["nav_kf_window_s"]
        if self.localizing:
            self.last_vio_xy = None   # 建圖圈中由 on_reset 設成最後一個關鍵幀的位置
        self.get_logger().info(f"發布新錨點 ({xy[0]:.2f}, {xy[1]:.2f}, {np.degrees(yaw):.1f}°)，回到一般模式")

    def on_info(self, msg: CameraInfo) -> None:
        if self.intr is None:
            self.intr = np.array(msg.k, dtype=np.float64).reshape(3, 3)

    @staticmethod
    def stamp_ns(msg) -> int:
        return msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec

    def on_image(self, msg: Image) -> None:
        # 先只存訊息，等深度到了真的要用才轉灰階（影像 20 Hz、實際只用約 5 Hz）
        t = self.stamp_ns(msg)
        self.images[t] = msg
        for old in [k for k in self.images if k < t - 2_000_000_000]:
            del self.images[old]
        depth = self.pending_depth.pop(t, None)
        if depth is not None:
            self.on_depth(depth, waited=True)

    def log_depth_stats(self, msg) -> None:
        now = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.depth_stats["深度"] += 1
        if self.depth_stats_t is None:
            self.depth_stats_t = now
        elif now - self.depth_stats_t >= 20.0:
            self.get_logger().info(f"20 s 深度去向：{dict(self.depth_stats)}，影像暫存 {len(self.images)}")
            self.depth_stats.clear()
            self.depth_stats_t = now

    def camera_pose(self, msg) -> np.ndarray | None:
        try:
            tf = self.tf_buffer.lookup_transform("map", self.camera_frame, Time.from_msg(msg.header.stamp),
                                                 Duration(seconds=0.2))
        except TransformException:
            return None
        return transform_to_matrix(tf)

    def on_depth(self, msg: Image, waited: bool = False) -> None:
        if self.intr is None or msg.encoding != "32FC1":
            return
        t = self.stamp_ns(msg)
        image = self.images.get(t)
        if not waited:
            self.log_depth_stats(msg)
        if image is None:
            if self.image_wait_ns > 0:
                self.pending_depth[t] = msg      # 等影像（on_image 收到同時間戳的影像時再處理）
                for old in [k for k in self.pending_depth if k < t - self.image_wait_ns]:
                    del self.pending_depth[old]
                    self.depth_stats["找不到對應影像"] += 1
                return
            self.depth_stats["找不到對應影像"] += 1
            return
        img = np.frombuffer(image.data, np.uint8).reshape(image.height, image.step)[:, : image.width * 3]
        gray = cv2.cvtColor(img.reshape(image.height, image.width, 3), cv2.COLOR_RGB2GRAY)
        now = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.global_mode:
            # VIO 重啟後：當下的 map 位姿不可信，只做全域重新定位
            if now - self.last_try >= self.cfg["global_period_s"]:
                self.last_try = now
                self.global_depth = np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.step // 4)[:, : msg.width]
                try:
                    result = self.global_localize(gray, msg.header.stamp)
                except Exception as e:   # 同上：出錯只記錄，下一張影像再試
                    self.get_logger().error(f"全域重新定位出錯：{e!r}")
                    result = "出錯"
                self.global_stats[result] += 1
                if sum(self.global_stats.values()) % 10 == 0:
                    self.get_logger().info(f"全域重新定位嘗試統計：{dict(self.global_stats)}")
            return
        if getattr(self, "boot_unanchored", False):
            return   # 載入地圖包開機、vio_guard 還沒觸發開機恢復：map 位姿是假的，不做一般重新定位、不存關鍵幀
        if not self.localizing and now < self.settle_until:
            self.depth_stats["等錨點生效"] += 1   # 建圖圈剛重新錨定（publish_anchor）：不存關鍵幀、不累計距離
            return
        t_map_cam = self.camera_pose(msg)
        if t_map_cam is None:
            self.depth_stats["查不到 TF"] += 1
            return
        self.pose_hist.append((now, t_map_cam))
        while self.pose_hist and now - self.pose_hist[0][0] > 30.0:
            self.pose_hist.popleft()
        depth = np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.step // 4)[:, : msg.width]
        if self.first_depth_t is None:
            self.first_depth_t = now
        if self.last_vio_xy is not None:
            step = float(np.linalg.norm(t_map_cam[:2, 3] - self.last_vio_xy))
            self.traveled += step
            self.since_anchor += step
        self.last_vio_xy = t_map_cam[:2, 3].copy()
        if self.loop_mode:
            if now - self.last_try >= self.cfg["localize_period_s"]:
                self.last_try = now
                self.close_loop(gray, t_map_cam, msg.header.stamp)
            return
        if not self.localizing:
            # 起點關鍵幀：出發前（還沒移動）就存，不等暖機。b1_gt3 起步後 10 s 內 VIO 漂了 0.5 m，暖機後才存的
            # 前段關鍵幀已經偏了，迴環修正只量到 0.07 m，整張地圖偏 0.5 m（更新紀錄 020）
            if not self.origin_done and not self.keyframes and self.traveled < 0.05:
                self.add_keyframe(gray, depth, t_map_cam, now)
                if self.keyframes:
                    self.keyframes[-1].origin = True
                    self.origin_done = True   # 只存一次：失效回滾後關鍵幀清空、距離歸零時不能再當起點
                    self.get_logger().info("已存起點關鍵幀（出發前）")
                return
            if now - self.first_depth_t < self.cfg["keyframe_warmup_s"]:
                return
            if needs_keyframe(t_map_cam, self.last_kf_pose, self.cfg["keyframe_dist_m"], self.cfg["keyframe_angle_deg"]):
                self.add_keyframe(gray, depth, t_map_cam, now)
            return
        if self.nav_kf_from <= now < self.nav_kf_until:
            self.maybe_add_nav_keyframe(gray, depth, t_map_cam, now)
        self.depth_stats["導航中"] += 1
        if now - self.last_try >= self.cfg["localize_period_s"]:
            self.last_try = now
            self.depth_stats["嘗試修正"] += 1
            try:
                self.localize(gray, t_map_cam, msg.header.stamp)
            except Exception as e:   # 一次比對出錯不能讓節點結束（demo_interior13：節點結束後 14 次重啟都無法錨定）
                self.get_logger().error(f"一般重新定位出錯：{e!r}")

    def add_keyframe(self, gray, depth, t_map_cam, stamp: float) -> None:
        kps, desc = self.orb.detectAndCompute(gray, None)
        if desc is None or len(kps) < 50:
            return
        uv = np.array([k.pt for k in kps])
        ui, vi = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        z = depth[np.clip(vi, 0, depth.shape[0] - 1), np.clip(ui, 0, depth.shape[1] - 1)].astype(np.float64)
        valid = np.isfinite(z) & (z > 0.2) & (z < 6.0)
        k_inv = np.linalg.inv(self.intr)
        rays = (k_inv @ np.vstack([uv.T, np.ones(len(uv))])).T
        pts_cam = rays * z[:, None]
        pts_map = pts_cam @ t_map_cam[:3, :3].T + t_map_cam[:3, 3]
        pts_map[~valid] = np.nan
        brk = getattr(self, "lap_break_pending", False) and not self.localizing and bool(self.keyframes)
        self.keyframes.append(Keyframe(t_map_cam.copy(), uv, desc, pts_map, self.traveled, stamp, after_recovery=brk))
        if brk:
            self.lap_break_pending = False
            self.get_logger().info(f"重新錨定後第一個建圖圈關鍵幀（第 {len(self.keyframes) - 1} 個）：位姿圖裡和前一個斷開")
        self.last_kf_pose = t_map_cam
        if self.cfg["loop_detect"] and self.cfg["loop_posegraph"] and not self.localizing:
            self.detect_lap_loops(self.keyframes[-1])

    def detect_lap_loops(self, new: Keyframe) -> None:
        """新關鍵幀對走過距離差夠大的舊關鍵幀找外觀迴環（不看 VIO 位置），結果留給位姿圖。"""
        older = [kf for kf in self.keyframes[:-1] if not kf.nav and new.traveled - kf.traveled >= self.cfg["loop_min_gap_m"]]
        if not older:
            return
        try:
            found = detect_loops(new, older, self.ratio_matcher, self.intr, self.cfg["loop_top_k"], self.cfg["min_inliers"])
        except Exception as e:   # 偵測出錯不能影響建圖
            self.get_logger().warn(f"外觀迴環偵測出錯：{e!r}")
            return
        for k, meas, inl, _score in found:
            self.loop_edges.append((new, older[k], meas, inl))
        self.count_lap(new, [(older[k], inl) for k, _m, inl, _s in found])
        if found:
            best = max(found, key=lambda f: f[2])
            self.get_logger().info(f"外觀迴環：關鍵幀（走了 {new.traveled:.1f} m）對 {len(found)} 個舊關鍵幀通過 PnP，"
                                   f"最多內點 {best[2]}（走了 {older[best[0]].traveled:.1f} m 時存的）；累計 {len(self.loop_edges)} 條")

    def count_lap(self, new: Keyframe, matched: list) -> None:
        """外觀迴環對到出發點附近的關鍵幀（內點夠多）就算繞完一圈；同一次回到出發點只算一次（再走 2 × loop_min_gap_m 以上才算下一圈）。"""
        first = next((kf.traveled for kf in self.keyframes if not kf.nav), None)
        if first is None:
            return
        hit = any(kf.traveled - first <= self.cfg["lap_start_window_m"] and inl >= self.cfg["lap_min_inliers"] for kf, inl in matched)
        if not hit or (self.last_lap_traveled is not None and new.traveled - self.last_lap_traveled < 2 * self.cfg["loop_min_gap_m"]):
            return
        self.laps += 1
        self.last_lap_traveled = new.traveled
        self.laps_pub.publish(Int32(data=self.laps))
        self.get_logger().info(f"外觀回到出發點：建圖圈第 {self.laps} 圈（走了 {new.traveled:.1f} m）")

    def maybe_add_nav_keyframe(self, gray, depth, t_map_cam, stamp: float) -> None:
        n_nav = sum(kf.nav for kf in self.keyframes)
        if n_nav >= self.cfg["nav_kf_max"]:
            return
        here, fwd = t_map_cam[:2, 3], t_map_cam[:3, 2]
        for kf in self.keyframes:   # 同方向、太近的已經有了
            if np.linalg.norm(kf.t_map_cam[:2, 3] - here) < self.cfg["nav_kf_dist_m"] and float(kf.t_map_cam[:3, 2] @ fwd) > 0.7:
                return
        n = len(self.keyframes)
        self.add_keyframe(gray, depth, t_map_cam, stamp)
        if len(self.keyframes) > n:
            self.keyframes[-1].nav = True
            self.get_logger().info(f"補存導航關鍵幀（第 {n_nav + 1} 個）於 ({here[0]:.2f}, {here[1]:.2f})")

    def keyframe_matches(self, kps, desc, keyframes: list[Keyframe]) -> list[tuple[np.ndarray, np.ndarray, int]]:
        """當下畫面對每張關鍵幀做 2-NN 比例測試（有 GPU 就一次在 GPU 上比完，見 nav/hamming.py）。
        回傳每張的 (有深度的地圖點, 對應像素, 通過比例測試的匹配數)。"""
        kp_xy = np.array([k.pt for k in kps], np.float64).reshape(-1, 2)
        out = []
        for kf, m in zip(keyframes, self.ratio_matcher.match(desc, [kf.descriptors for kf in keyframes])):
            p3 = kf.points_map[m[:, 1]].astype(np.float64)
            ok = np.all(np.isfinite(p3), axis=1)
            out.append((p3[ok], kp_xy[m[ok, 0]], len(m)))
        return out

    def pnp(self, gray, keyframes: list[Keyframe]) -> tuple[np.ndarray, int] | None:
        """當下影像對指定關鍵幀做 PnP，回傳 (T_map_cam, 內點數)。"""
        kps, desc = self.orb.detectAndCompute(gray, None)
        if desc is None:
            return None
        matches = self.keyframe_matches(kps, desc, keyframes)
        obj = np.concatenate([o for o, _, _ in matches]) if matches else np.zeros((0, 3))
        img = np.concatenate([i for _, i, _ in matches]) if matches else np.zeros((0, 2))
        if len(obj) < self.cfg["min_inliers"]:
            return None
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(obj, img, self.intr, None, reprojectionError=3.0,
                                                     iterationsCount=300, confidence=0.99, flags=cv2.SOLVEPNP_EPNP)
        if not ok or inliers is None or len(inliers) < self.cfg["min_inliers"]:
            return None
        idx = inliers[:, 0]
        rvec, tvec = cv2.solvePnPRefineLM(obj[idx], img[idx], self.intr, None, rvec, tvec)
        r, _ = cv2.Rodrigues(rvec)
        return np.linalg.inv(se3(r, tvec[:, 0])), len(idx)

    def close_loop(self, gray, t_map_cam_vio, stamp) -> None:
        """對建圖圈前段的關鍵幀定位，求整圈漂移並修正關鍵幀、map → odom，通知 live_mapper 重建地圖。"""
        if not self.keyframes:
            return
        now = stamp.sec + stamp.nanosec * 1e-9
        if self.loop_started is None:
            self.loop_started = now
        elapsed, wait = now - self.loop_started, self.cfg["loop_fallback_s"]
        # 迴環量測正在累積一致票時多等一倍時間
        if (self.cfg["loop_posegraph"] and wait > 0 and not self.loop_fallback_done
                and elapsed >= wait and (not self.loop_votes or elapsed >= 2 * wait)):
            self.loop_fallback_done = True   # 只試一次；失敗就繼續照原本的方式等迴環量測
            if self.open_lap(t_map_cam_vio, stamp):
                return
        early = [kf for kf in self.keyframes if kf.traveled <= self.cfg["loop_early_frac"] * self.traveled]
        loop_max = loop_drift_limit(self.cfg["loop_max_m"], self.cfg["loop_max_frac"], self.traveled)
        here = t_map_cam_vio[:3, 3]
        fwd = t_map_cam_vio[:3, 2]
        # 漂移可能比一般重新定位大：搜尋半徑放寬到 loop_max_m + 1 m
        cands = [kf for kf in early if np.linalg.norm(kf.t_map_cam[:2, 3] - here[:2]) < loop_max + 1.0
                 and float(kf.t_map_cam[:3, 2] @ fwd) > 0.5]
        cands.sort(key=lambda kf: np.linalg.norm(kf.t_map_cam[:2, 3] - here[:2]))
        # 起點關鍵幀在候選內就先單獨用它：它是唯一沒有漂移的基準，和已經偏掉的前段關鍵幀混在一起會被拉偏
        origin = [kf for kf in cands if kf.origin]
        res = self.pnp(gray, origin) if origin else None
        if res is None:
            res = self.pnp(gray, cands[:4])
        if res is None:
            near = min(early, key=lambda kf: np.linalg.norm(kf.t_map_cam[:2, 3] - here[:2]), default=None)
            detail = "" if near is None else (f"；最近的前段關鍵幀距離 {np.linalg.norm(near.t_map_cam[:2, 3] - here[:2]):.2f} m、"
                                             f"朝向夾角 {np.degrees(np.arccos(np.clip(near.t_map_cam[:3, 2] @ fwd, -1, 1))):.0f}°、"
                                             f"建立時走了 {near.traveled:.1f} m")
            self.get_logger().info(f"迴環修正：前段關鍵幀 {len(early)} 個、候選 {len(cands)} 個，匹配不足{detail}")
            return
        corr = correction_4dof(res[0], t_map_cam_vio)
        shift_xy = corr[:2, 3] + corr[:2, :2] @ here[:2] - here[:2]
        yaw = yaw_of(corr[:3, :3])
        if np.linalg.norm(shift_xy) > loop_max:
            self.get_logger().warn(f"迴環修正：漂移 {np.linalg.norm(shift_xy):.2f} m 超過上限 {loop_max:.2f} m，忽略")
            return
        if self.loop_votes and not all(consistent(v, (shift_xy, yaw), self.cfg["consistency_m"], self.cfg["consistency_deg"])
                                       for v in self.loop_votes):
            self.loop_votes = []
        self.loop_votes.append((shift_xy, yaw))
        self.get_logger().info(f"迴環修正：漂移 {np.linalg.norm(shift_xy):.2f} m、{math.degrees(yaw):.1f}°（內點 {res[1]}），"
                               f"一致票數 {len(self.loop_votes)}/{self.cfg['anchor_votes']}")
        if len(self.loop_votes) < self.cfg["anchor_votes"]:
            return
        shift_xy = np.mean([v[0] for v in self.loop_votes], axis=0)
        yaw = float(np.mean([v[1] for v in self.loop_votes]))
        center = (float(here[0]), float(here[1]))
        total = max(self.traveled, 1e-6)
        t_map_odom = self.lookup_map_odom(stamp)
        if t_map_odom is None:
            self.loop_votes = []
            return
        self.dump_keyframes(center, shift_xy, yaw, t_map_cam_vio, stamp)
        loop_frame = partial_loop_correction(center, shift_xy, yaw, 1.0)   # 迴環量測那一幀的修正（左乘）
        node_corr = self.lap_posegraph(stamp, t_map_cam_vio, loop_frame) if self.cfg["loop_posegraph"] else None
        if node_corr is not None:
            # 位姿圖：每個關鍵幀各自的修正；迴環量測那一幀（最後一個節點）的修正決定新的錨點
            self.apply_node_corrections(node_corr[:-1])
            loop_frame = correction_matrix2(node_corr[-1][1:])
        else:
            for kf in self.keyframes:
                c = partial_loop_correction(center, shift_xy, yaw, min(kf.traveled / total, 1.0))
                kf.t_map_cam = c @ kf.t_map_cam
                kf.points_map = kf.points_map @ c[:3, :3].T + c[:3, 3]
        loop_msg = {"center": center, "shift_xy": [float(v) for v in shift_xy], "yaw": yaw, "traveled": float(self.traveled)}
        if node_corr is not None:
            loop_msg["keyframes"] = node_corr   # [[時間戳, tx, ty, yaw], ...]：live_mapper 依時間內插修正每張深度
        self.publish_loop(loop_frame, t_map_odom, stamp, loop_msg)
        self.get_logger().info(f"迴環修正完成：整圈漂移 {np.linalg.norm(shift_xy):.2f} m、{math.degrees(yaw):.1f}°，"
                               f"已修正 {len(self.keyframes)} 個關鍵幀")

    def open_lap(self, t_map_cam_vio, stamp) -> bool:
        """close_loop 一直沒成功（沒停回出發的位置和方向）：只用途中的迴環跑位姿圖並發布。成功回傳 True。"""
        t_map_odom = self.lookup_map_odom(stamp)
        if t_map_odom is None:
            return False
        here = t_map_cam_vio[:3, 3]
        node_corr = self.lap_posegraph(stamp)
        if node_corr is None:
            self.dump_keyframes((float(here[0]), float(here[1])), np.zeros(2), 0.0, t_map_cam_vio, stamp, open_lap=True)
            return False
        loop_frame = correction_matrix2(node_corr[-1][1:])   # 最後一個關鍵幀的修正當作現在的修正
        shift_xy = (loop_frame @ np.array([here[0], here[1], here[2], 1.0]))[:2] - here[:2]
        yaw = yaw_of(loop_frame[:3, :3])
        center = (float(here[0]), float(here[1]))
        self.dump_keyframes(center, shift_xy, yaw, t_map_cam_vio, stamp, open_lap=True)
        self.apply_node_corrections(node_corr)
        loop_msg = {"center": center, "shift_xy": [float(v) for v in shift_xy], "yaw": yaw, "traveled": float(self.traveled),
                    "keyframes": node_corr, "open": True}
        self.publish_loop(loop_frame, t_map_odom, stamp, loop_msg)
        self.get_logger().info(f"迴環修正（沒有回到起點，只用途中的迴環）：現在的位置修正 {np.linalg.norm(shift_xy):.2f} m、"
                               f"{math.degrees(yaw):.1f}°，已修正 {len(self.keyframes)} 個關鍵幀")
        return True

    def lookup_map_odom(self, stamp) -> np.ndarray | None:
        try:
            return transform_to_matrix(self.tf_buffer.lookup_transform("map", "odom", Time.from_msg(stamp), Duration(seconds=0.2)))
        except TransformException:
            self.get_logger().warn("迴環修正：查不到 map → odom，放棄")
            return None

    def apply_node_corrections(self, node_corr) -> None:
        """位姿圖每個關鍵幀節點的 [時間戳, tx, ty, yaw]（依序對應 self.keyframes）左乘到關鍵幀位姿與 3D 點。"""
        for kf, (_t, *c) in zip(self.keyframes, node_corr):
            m = correction_matrix2(c)
            kf.t_map_cam = m @ kf.t_map_cam
            kf.points_map = kf.points_map @ m[:3, :3].T + m[:3, 3]

    def publish_loop(self, loop_frame: np.ndarray, t_map_odom: np.ndarray, stamp, loop_msg: dict) -> None:
        """新的錨點（loop_frame 左乘 map → odom）與 /reloc/loop_closed，結束迴環模式。"""
        anchor = loop_frame @ t_map_odom
        msg = PoseStamped()
        msg.header.stamp, msg.header.frame_id = stamp, "map"
        msg.pose.position.x, msg.pose.position.y = float(anchor[0, 3]), float(anchor[1, 3])
        q = matrix_to_quat(rot_z(yaw_of(anchor[:3, :3])))
        msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w = q
        self.anchor_pub.publish(msg)
        self.loop_pub.publish(String(data=json.dumps(loop_msg)))
        self.loop_mode, self.loop_votes = False, []
        self.cumulative[:] = 0.0
        self.anchor_narrow = False

    def lap_posegraph(self, stamp, t_map_cam_vio: np.ndarray | None = None, loop_frame: np.ndarray | None = None):
        """建圖圈關鍵幀的位姿圖優化（nav/posegraph.py）。有 loop_frame（迴環量測）時回傳每個節點（關鍵幀依序 + 迴環量測那一幀）的
        [時間戳, tx, ty, yaw]（左乘到 map 的平面修正）；沒有時只有關鍵幀節點、只用途中的迴環邊（至少 loop_open_min_edges 條）。
        失敗回傳 None（有迴環量測時改用線性分攤）。"""
        lap = self.keyframes
        if not lap or not lap[0].origin or any(kf.nav for kf in lap):
            self.get_logger().warn("位姿圖：關鍵幀不是從起點開始或混有導航關鍵幀，改用線性分攤")
            return None
        close = loop_frame is not None
        last = pose2(t_map_cam_vio) if close else None
        index = {id(kf): k for k, kf in enumerate(lap)}
        extra = [(index[id(a)], index[id(b)], m) for a, b, m, inl in self.loop_edges
                 if id(a) in index and id(b) in index and inl >= self.cfg["loop_edge_min_inliers"]]
        breaks = [k for k, kf in enumerate(lap) if kf.after_recovery]
        try:
            depth_edges = (depth_odom_edges(lap, self.intr, min_inliers=self.cfg["loop_depth_edge_min_inliers"],
                                            weight=self.cfg["loop_depth_edge_weight"], breaks=breaks)
                           if self.cfg["loop_depth_edges"] else [])
            opt, n_loop = lap_graph(lap, self.intr, last, pose2(loop_frame @ t_map_cam_vio) if close else None,
                                    extra_edges=extra, support={"min_support": self.cfg["loop_support_min"]},
                                    vio_gate=self.cfg["loop_vio_gate"], breaks=breaks, abs_edges=depth_edges)
        except Exception as e:   # 優化失敗不能讓迴環修正整個失敗
            self.get_logger().warn(f"位姿圖優化失敗：{e!r}" + ("，改用線性分攤" if close else ""))
            return None
        if not close and n_loop < self.cfg["loop_open_min_edges"]:
            self.get_logger().info(f"位姿圖（沒有迴環量測）：途中迴環邊 {n_loop} 條（外觀候選 {len(extra)} 條），"
                                   f"不到 {self.cfg['loop_open_min_edges']} 條，不修正")
            return None
        out = [[float(kf.stamp), *map(float, correction2(pose2(kf.t_map_cam), opt[k]))] for k, kf in enumerate(lap)]
        if close:
            t_loop = stamp.sec + stamp.nanosec * 1e-9
            out.append([t_loop, *map(float, correction2(last, opt[-1]))])
        moved = [math.hypot(c[1], c[2]) for c in out]
        self.get_logger().info(f"位姿圖：{len(lap)} 個關鍵幀、{n_loop} 條迴環邊（外觀候選 {len(extra)} 條）"
                               f"{f'、深度位移邊 {len(depth_edges)} 條' if self.cfg['loop_depth_edges'] else ''}"
                               f"{'' if close else '、沒有迴環量測'}；各節點修正 中位 {np.median(moved):.2f} m、最大 {max(moved):.2f} m")
        return out

    def dump_keyframes(self, center, shift_xy, yaw: float, t_map_cam_vio: np.ndarray, stamp, open_lap: bool = False) -> None:
        """把建圖圈的關鍵幀（迴環修正前）存成 pickle，離線試位姿圖優化用（keyframe_dump 參數，空字串不存）。"""
        path = self.cfg["keyframe_dump"]
        if not path:
            return
        import pickle
        data = {"keyframes": [dataclasses.asdict(kf) for kf in self.keyframes], "intr": self.intr,
                "loop": {"center": center, "shift_xy": np.asarray(shift_xy), "yaw": yaw, "t_map_cam_vio": t_map_cam_vio,
                         "stamp": stamp.sec + stamp.nanosec * 1e-9, "traveled": self.traveled, "open": open_lap}}
        index = {id(kf): k for k, kf in enumerate(self.keyframes)}
        data["loop_edges"] = [(index[id(a)], index[id(b)], np.asarray(m), inl) for a, b, m, inl in self.loop_edges
                              if id(a) in index and id(b) in index]
        try:
            with open(path, "wb") as f:
                pickle.dump(data, f)
            self.get_logger().info(f"建圖圈關鍵幀 {len(self.keyframes)} 個存到 {path}")
        except OSError as e:
            self.get_logger().warn(f"存關鍵幀失敗：{e!r}")

    def localize(self, gray, t_map_cam_vio, stamp) -> None:
        self.stats["attempts"] += 1
        result = self._localize(gray, t_map_cam_vio, stamp)
        self.local_reasons[result] += 1
        if self.stats["attempts"] % 20 == 0:
            self.get_logger().info(f"一般重新定位結果統計：{dict(self.local_reasons)}")

    def _localize(self, gray, t_map_cam_vio, stamp) -> str:
        """回傳這次的結果（統計用）。"""
        kps, desc = self.orb.detectAndCompute(gray, None)
        if desc is None or not self.keyframes:
            return "沒有特徵點"
        here = t_map_cam_vio[:3, 3]
        cands = visible_keyframes(self.keyframes, t_map_cam_vio, self.intr)
        if not cands:
            return "沒有候選關鍵幀"
        # 依 VIO 預測的位姿做投影引導匹配（視角差大時比全域暴力匹配穩，見 guided_matches）
        kp_xy = np.array([k.pt for k in kps], np.float64)
        t_cam_map = np.linalg.inv(t_map_cam_vio)
        obj, img = [], []
        for kf in cands:
            o, i = guided_matches(kp_xy, desc, kf, t_cam_map, self.intr)
            obj.extend(o)
            img.extend(i)
        if len(obj) < self.cfg["min_inliers"]:
            # 漂移大到投影偏出搜尋半徑時（正是最需要修正的時候）引導匹配找不到：改用全域暴力匹配
            # （b4_gt2：錨定後 VIO 漂了約 0.9 m，57 s 內沒有接受任何修正）
            matches = self.keyframe_matches(kps, desc, cands)
            obj = [p for o, _, _ in matches for p in o]
            img = [q for _, i, _ in matches for q in i]
        if len(obj) < self.cfg["min_inliers"]:
            self.stats["rejected"] += 1
            return "匹配太少"
        obj, img = np.array(obj, np.float64), np.array(img, np.float64)
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(obj, img, self.intr, None, reprojectionError=3.0,
                                                     iterationsCount=200, confidence=0.99, flags=cv2.SOLVEPNP_EPNP)
        if not ok or inliers is None or len(inliers) < self.cfg["min_inliers"]:
            self.stats["rejected"] += 1
            return "PnP 內點太少"
        idx = inliers[:, 0]
        rvec, tvec = cv2.solvePnPRefineLM(obj[idx], img[idx], self.intr, None, rvec, tvec)
        r, _ = cv2.Rodrigues(rvec)
        t_cam_map = se3(r, tvec[:, 0])
        t_map_cam_reloc = np.linalg.inv(t_cam_map)
        corr = correction_4dof(t_map_cam_reloc, t_map_cam_vio)
        shift = float(np.linalg.norm(corr[:2, 3] + corr[:2, :2] @ here[:2] - here[:2]))
        # 內點到相機的中位距離：房間內部只看得到建圖圈在外圍拍的關鍵幀，遠處的點給的修正可能較差（b34_s33，診斷用）
        rng = float(np.median(np.linalg.norm(obj[idx] - t_map_cam_reloc[:3, 3], axis=1)))
        dyaw = abs(math.degrees(yaw_of(corr[:3, :3])))
        if shift > self.cfg["max_correction_m"] or dyaw > self.cfg["max_correction_deg"]:
            self.stats["rejected"] += 1
            self.get_logger().warn(f"修正量過大，忽略（{shift:.2f} m、{dyaw:.1f}°、內點 {len(idx)}、距離 {rng:.1f} m）")
            return "修正量過大"
        if weak_large_correction(shift, len(idx), self.cfg):
            self.stats["rejected"] += 1
            self.get_logger().warn(f"修正大但內點不夠，忽略（{shift:.2f} m、{dyaw:.1f}°、內點 {len(idx)}、距離 {rng:.1f} m）")
            return "大修正內點不足"
        # 以車子目前位置為中心的修正：平移 shift_xy、旋轉 yaw
        shift_xy = corr[:2, 3] + corr[:2, :2] @ here[:2] - here[:2]
        yaw = yaw_of(corr[:3, :3])
        # b22_s3：車子正對 0.6 m 外的障礙物時連續兩次一致但錯誤的修正（修正前誤差只有 0.16 m），把車子在地圖上的位置推到
        # 障礙物邊上 0.09 m，之後路線、原地轉、倒車都被當成碰撞，卡到逾時（更新紀錄 025）
        # tf_bridge 只套用 smoothing 比例：套用後與完整修正的位置都要檢查（b22_s3 的完整修正把相機推過障礙物到另一側，
        # 只看終點檢查不出來，套用一半的位置正好在障礙物裡）
        if self.map is not None and any(
                correction_into_obstacle(self.map[0], self.map[1], self.map[2], here[:2], here[:2] + f * shift_xy,
                                         self.cfg["corr_free_radius_m"]) for f in (self.cfg["smoothing"], 1.0)):
            self.stats["rejected"] += 1
            self.get_logger().warn(f"修正後在地圖障礙物旁，忽略（{shift:.2f} m、{dyaw:.1f}°、內點 {len(idx)}；"
                                   f"位移 ({shift_xy[0]:+.2f}, {shift_xy[1]:+.2f})、修正前 ({here[0]:+.2f}, {here[1]:+.2f})）")
            return "修正後在障礙物旁"
        if self.pending is None or not consistent(self.pending, (shift_xy, yaw),
                                                  self.cfg["consistency_m"], self.cfg["consistency_deg"]):
            self.pending = (shift_xy, yaw)
            self.stats["inconsistent"] += 1
            return "等下一次確認"
        shift_xy = (shift_xy + self.pending[0]) / 2
        yaw = (yaw + self.pending[1]) / 2
        self.pending = None
        budget = correction_budget(self.cfg, self.since_anchor, self.fresh, self.anchor_narrow)
        applied = self.cumulative[:2] + self.cfg["smoothing"] * shift_xy
        if np.linalg.norm(applied) > budget:
            self.stats["over_budget"] += 1
            self.get_logger().warn(f"累計修正 {np.linalg.norm(applied):.2f} m 超過上限 {budget:.2f} m，忽略"
                                   f"（位移 ({shift_xy[0]:+.2f}, {shift_xy[1]:+.2f})、修正前 ({here[0]:+.2f}, {here[1]:+.2f})）")
            return "累計超過上限"
        self.cumulative[:2] = applied
        self.cumulative[2] += self.cfg["smoothing"] * yaw
        r = rot_z(yaw)
        corr = se3(r, np.array([*(here[:2] + shift_xy), 0.0]) - r @ np.array([here[0], here[1], 0.0]))
        self.stats["accepted"] += 1
        msg = PoseStamped()
        msg.header.stamp, msg.header.frame_id = stamp, "map"
        msg.pose.position.x, msg.pose.position.y = float(corr[0, 3]), float(corr[1, 3])
        q = matrix_to_quat(corr[:3, :3])
        msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w = q
        self.pub.publish(msg)
        self.get_logger().info(f"重新定位：修正 {shift:.2f} m、{dyaw:.1f}°（內點 {len(idx)}、距離 {rng:.1f} m，"
                               f"累計接受 {self.stats['accepted']}/{self.stats['attempts']}）")
        if shift < self.cfg["nav_kf_max_shift_m"] and dyaw < self.cfg["nav_kf_max_deg"]:
            self.nav_kf_from = -math.inf
            self.nav_kf_until = stamp.sec + stamp.nanosec * 1e-9 + self.cfg["nav_kf_window_s"]
        return "接受"


def main() -> int:
    rclpy.init()
    node = Relocalizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.get_logger().info(f"統計 {node.stats}，關鍵幀 {len(node.keyframes)}")
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
