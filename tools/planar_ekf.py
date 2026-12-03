"""平面 EKF（076）：地板里程（tools/floor_odom.py 的車身速度）+ 陀螺儀 z → 2D 里程計（x, y, 航向），不靠 VIO、公尺尺度。

概念參考 quandy2020/autonomy 的 fusion/PlanarEkf（Apache-2.0；輪速 + 陀螺儀的平面 EKF、輪速逾時、依時間排序），程式自己重寫。
  狀態 [x, y, θ, vx, vy, ω, b]：vx vy 是 base_link 的車身速度，b 是陀螺儀零點
  預測：等速模型，vx vy ω 隨機漫步；地板斷掉超過 decay_after（約兩張畫面）時 vx vy 往 0 衰減（車可能已經停了，不要一直用舊速度往前推；
  只漏一張畫面時少算不到 1 mm）
  量測：地板 [vx, vy, ω]（時間 = 畫面 t_mid + 相機時間差 td，換成 IMU 時間）；陀螺儀 ω + b
  地板靜止（|vx| |vy| < 5 mm/s、|ω| < 0.005 rad/s）時當零速更新，用很小的雜訊（11-24 錄影靜止時地板的標準差約 0.0005）：
  零點只在車停著時更新（開頭靜止、每次停車；最後一筆地板是靜止且沒逾時），車在動時零點的增益設 0（Schmidt：當作已知量，
  協方差用 Joseph 形式照樣正確）。轉彎時地板和陀螺儀的轉速比例差 2.8%，讓零點從轉彎學會被比例誤差帶偏：
  第一版這樣做，11-24 A 段零點跑到 −0.0104（停車時量到 −0.0118），航向誤差 16–19°
  地板量測先做卡方門檻：和目前狀態差太多就丟掉（快速原地轉 2.6 rad/s 時地板算的轉角會錯，11-24 錄影 C 段 −122° 對陀螺儀 −78°）；
  斷掉超過 floor_timeout 後第一筆不檢查，直接用

為什麼保留側向速度 vy：四輪滑移轉向原地轉的中心不在後軸（base_link），11-24 錄影地板量到原地轉時 base_link 側向速度約 −0.13 × ω（m/s）。
陀螺儀零點：MPU6050 在 11-24 錄影約 −0.0118 rad/s、整段 1.6 h 穩定；/imu/data 沒扣，EKF 自己估（只在停車時）。

離線（讀 tools/floor_odom.py 的 CSV 和 hint_replay 存的 imu_gz_acc.npy）：
  python tools/planar_ekf.py --run outputs/real/<run> [--est <VIO estimate.tum>（取同一段時間並比較）| --start 秒 --duration 秒]
                             [--manifest <car.json>] [--out <輸出資料夾>]
  輸出 floor_ekf.tum（x y 0 + 航向四元數，IMU 時間）、floor_ekf.json（路程、零點、地板採用 / 丟掉筆數、和 VIO 比）
即時 ROS 節點（訂 floor_odom.py 發的 /wheel/odom 與 /imu/data，發 /floor_ekf/odom）：
  python tools/planar_ekf.py --ros-args -p manifest:=<car.json> [-p tum:=<輸出.tum>] [-p reorder_s:=0.8] [-p publish_tf:=false]
  手機畫面送到主機晚（074：開車時中位 0.26 s、最多 0.67 s），地板量測要等：正式狀態落後 reorder_s，發布時再把緩衝區已到的量測
  暫時套上、推到最新陀螺儀時間（odom 不會因為緩衝變舊）。結束時印出地板量測實際晚多少，緩衝不夠時「晚到丟掉」會變多。
  地板量測只有 floor_odom 節點輸出的（RANSAC 內點 ≥ 30）；離線另外要求內點 ≥ 60（11-24 一段 280 s 只差 10–115 筆）。
  frame：odom_frame（預設 floor_odom）→ base_frame（預設 base_link）；publish_tf 預設關（和 slam_tf_bridge 的 odom → base_link 分開）
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

X, Y, TH, VX, VY, W, B = range(7)


@dataclass
class EkfParams:
    gyro_sigma: float = 0.06        # rad/s，單筆（200 Hz；11-24 開車時震動約 0.0065 rad/s/√Hz → ×√100）
    gyro_sigma_still: float = 0.003  # 停車時（馬達沒轉）：11-24 A 段地板靜止時陀螺儀標準差 0.0006–0.0008；
                                     # 一律用 0.06 的話零點學很慢（開頭靜止 14 s 只學到 −0.0106，實際 −0.0119）
    floor_sigma_v: float = 0.03     # m/s（11-24 錄影：側向速度扣掉 mount / 轉動項後殘差 0.02）
    floor_sigma_w: float = 0.05     # rad/s（地板轉速 vs 陀螺儀 1/15 s 平均的殘差 0.048）
    q_acc: float = 1.0              # 車身速度隨機漫步（m/s²/√s）
    q_alpha: float = 4.0            # 轉速隨機漫步（rad/s²/√s）
    q_bias: float = 1e-5            # 零點隨機漫步（rad/s/√s；11-24 錄影 1.6 h 內每 300 s 的零點都在 −0.0116 ~ −0.0120）
    still_v: float = 0.005          # 地板速度、轉速都小於這些值 → 零速更新
    still_w: float = 0.005
    still_sigma: float = 0.002      # 零速更新的雜訊（m/s 與 rad/s）
    bias0: float = 0.0
    bias0_sigma: float = 0.03
    gate_chi2: float = 16.27        # 3 自由度 99.9%
    gate_chi2_2: float = 13.82      # 2 自由度 99.9%（動的時候只用速度）
    # 080：動的時候地板轉速不用（航向只靠陀螺儀；停車時仍用地板轉速做零速更新、學零點）。12-02 第 2 輪繞一圈回原處（累計轉 1836°）
    # 和畫面參考比：用地板轉速航向差 +27.8°、不用 +0.8°（陀螺儀單獨 −0.5°）。地板轉速的誤差隨運動方式不同（078）
    floor_yaw_moving: bool = False
    floor_timeout: float = 0.5      # s
    decay_after: float = 0.15       # 地板斷掉多久開始衰減（s；畫面 15 Hz）
    decay_tau: float = 0.5          # 衰減時間常數（s）
    min_inliers: int = 60


def rot2(v: np.ndarray, a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


class PlanarEkf:
    def __init__(self, p: EkfParams | None = None, t0: float = 0.0):
        self.p = p or EkfParams()
        self.s = np.zeros(7)
        self.s[B] = self.p.bias0
        self.P = np.diag([1e-6, 1e-6, 1e-6, 0.1 ** 2, 0.1 ** 2, 0.1 ** 2, self.p.bias0_sigma ** 2])
        self.t = t0
        self.last_floor = -math.inf
        self.still = False          # 最後一筆用到的地板量測是靜止
        self.n_floor = self.n_rejected = self.n_gyro = self.n_still = 0

    def bias_learnable(self) -> bool:
        return self.still and self.t - self.last_floor <= self.p.floor_timeout

    def predict(self, t: float) -> None:
        dt = t - self.t
        if dt <= 0:
            return
        p, s = self.p, self.s
        th, vx, vy = s[TH], s[VX], s[VY]
        c, sn = math.cos(th), math.sin(th)
        F = np.eye(7)
        F[X, TH] = (-vx * sn - vy * c) * dt
        F[X, VX], F[X, VY] = c * dt, -sn * dt
        F[Y, TH] = (vx * c - vy * sn) * dt
        F[Y, VX], F[Y, VY] = sn * dt, c * dt
        F[TH, W] = dt
        s[X] += (vx * c - vy * sn) * dt
        s[Y] += (vx * sn + vy * c) * dt
        s[TH] += s[W] * dt
        if t - self.last_floor > p.decay_after:
            k = math.exp(-dt / p.decay_tau)
            s[VX] *= k
            s[VY] *= k
            F[VX, :] *= k
            F[VY, :] *= k
        self.P = F @ self.P @ F.T
        self.P[VX, VX] += p.q_acc ** 2 * dt
        self.P[VY, VY] += p.q_acc ** 2 * dt
        self.P[W, W] += p.q_alpha ** 2 * dt
        self.P[B, B] += p.q_bias ** 2 * dt
        self.t = t

    def _update(self, H: np.ndarray, r: np.ndarray, R: np.ndarray) -> None:
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        if not self.bias_learnable():
            K[B, :] = 0.0
        self.s += K @ r
        I_KH = np.eye(7) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T

    def update_gyro(self, t: float, gz: float) -> None:
        self.predict(t)
        H = np.zeros((1, 7))
        H[0, W] = H[0, B] = 1.0
        sig = self.p.gyro_sigma_still if self.bias_learnable() else self.p.gyro_sigma
        self._update(H, np.array([gz - self.s[W] - self.s[B]]), np.array([[sig ** 2]]))
        self.n_gyro += 1

    def update_floor(self, t: float, vx: float, vy: float, w: float, inliers: float = math.inf) -> bool:
        """地板量測（已換成 IMU 時間、車身座標）；回傳有沒有用。"""
        if inliers < self.p.min_inliers:
            return False
        self.predict(t)
        p = self.p
        still = bool(abs(vx) < p.still_v and abs(vy) < p.still_v and abs(w) < p.still_w)
        use_w = still or p.floor_yaw_moving
        H = np.zeros((3 if use_w else 2, 7))
        H[0, VX] = H[1, VY] = 1.0
        if use_w:
            H[2, W] = 1.0
        if still:
            R = np.diag([p.still_sigma ** 2] * 3)
        else:
            R = np.diag([p.floor_sigma_v ** 2, p.floor_sigma_v ** 2, p.floor_sigma_w ** 2][:len(H)])
        r = np.array([vx - self.s[VX], vy - self.s[VY], w - self.s[W]][:len(H)])
        if not still and t - self.last_floor <= p.floor_timeout:
            S = H @ self.P @ H.T + R
            if float(r @ np.linalg.solve(S, r)) > (self.p.gate_chi2 if use_w else self.p.gate_chi2_2):
                self.n_rejected += 1
                return False
        self.still = still
        self.last_floor = t
        self._update(H, r, R)
        self.n_floor += 1
        self.n_still += int(still)
        return True


class OrderedFusion:
    """依時間排序後餵 EKF，離線和即時共用（結果一致）。
    即時時地板速度比陀螺儀晚到（t_mid 比新畫面早約 33 ms，加上影像處理），先放緩衝區，只處理到「最新陀螺儀時間 − reorder_s」；
    比已處理時間還舊的量測丟掉並計數（n_late）。時間相同時陀螺儀先處理。"""

    def __init__(self, p: EkfParams | None = None, t0: float = 0.0, td: float = 0.0, cam_yaw: float = 0.0):
        self.ekf = PlanarEkf(p, t0=t0)
        self.td, self.cam_yaw = td, cam_yaw
        self.heap: list = []
        self.seq = 0
        self.n_late = 0
        self.rows: list[list[float]] = []      # 每筆地板量測後的狀態 (t, x, y, θ, vx, vy, ω, b, used)

    def _push(self, t: float, kind: int, data: tuple) -> None:
        heapq.heappush(self.heap, (t, kind, self.seq, data))
        self.seq += 1

    def add_gyro(self, t: float, gz: float) -> None:
        self._push(t, 0, (gz,))

    def add_floor(self, t_cam: float, vx: float, vy: float, w: float, inliers: float = math.inf) -> None:
        """地板量測（相機時間，floor_odom 的車身速度）；換成 IMU 時間、轉鏡頭 yaw。"""
        if self.cam_yaw:
            c, s = math.cos(self.cam_yaw), math.sin(self.cam_yaw)
            vx, vy = c * vx - s * vy, s * vx + c * vy
        self._push(t_cam + self.td, 1, (vx, vy, w, inliers))

    def predict_ahead(self, t_now: float) -> np.ndarray:
        """發布用：從正式狀態（落後 reorder_s）把緩衝區已到的量測（≤ t_now）套上、推到 t_now，只推平均值、不動正式狀態。
        陀螺儀 → ω = gz − b；地板 → vx, vy 直接換成量測值；地板斷掉超過 decay_after 一樣讓速度衰減。
        複製整個 EKF 重算的話 20 Hz 發布要吃約 25% CPU（緩衝 0.8 s ≈ 170 筆），這樣約 0.1 ms 一次。"""
        e, p = self.ekf, self.ekf.p
        st = e.s.copy()
        t, last_floor = e.t, e.last_floor

        def advance(t_to: float) -> float:
            dt = t_to - t
            if dt <= 0:
                return t
            c, sn = math.cos(st[TH]), math.sin(st[TH])
            st[X] += (st[VX] * c - st[VY] * sn) * dt
            st[Y] += (st[VX] * sn + st[VY] * c) * dt
            st[TH] += st[W] * dt
            if t_to - last_floor > p.decay_after:
                k = math.exp(-dt / p.decay_tau)
                st[VX] *= k
                st[VY] *= k
            return t_to

        for ti, kind, _, d in sorted(self.heap):
            if ti > t_now:
                break
            if ti < t:
                continue
            t = advance(ti)
            if kind == 0:
                st[W] = d[0] - st[B]
            elif d[3] >= p.min_inliers:
                st[VX], st[VY] = d[0], d[1]
                last_floor = ti
        advance(t_now)
        return st

    def process_until(self, t_until: float) -> int:
        """處理時間 ≤ t_until 的量測，回傳處理了幾筆地板量測。"""
        n = 0
        ekf = self.ekf
        while self.heap and self.heap[0][0] <= t_until:
            t, kind, _, d = heapq.heappop(self.heap)
            if t < ekf.t - 1e-9:
                self.n_late += 1
                continue
            if kind == 0:
                ekf.update_gyro(t, d[0])
            else:
                used = ekf.update_floor(t, *d)
                ekf.predict(t)
                self.rows.append([t, *ekf.s, float(used)])
                n += 1
        return n


def run_offline(floor: np.ndarray, imu: np.ndarray, td: float = 0.0, cam_yaw: float = 0.0,
                p: EkfParams | None = None, t0: float | None = None, t1: float | None = None) -> dict:
    """floor：CSV 陣列（t_mid, dt, v_fwd, v_lat, yaw_rate, inliers, points），時間是相機時間；imu：(t, gz, ...)。
    回傳每筆地板量測時的狀態 traj (t, x, y, θ, vx, vy, ω, b, used) 與統計。"""
    ft = floor[:, 0] + td
    lo = max(ft[0], imu[0, 0]) if t0 is None else t0
    hi = min(ft[-1], imu[-1, 0]) if t1 is None else t1
    fl = floor[(ft >= lo) & (ft <= hi)]
    ig = imu[(imu[:, 0] >= lo) & (imu[:, 0] <= hi)]
    fu = OrderedFusion(p, t0=lo, td=td, cam_yaw=cam_yaw)
    for t, gz in ig[:, :2]:
        fu.add_gyro(float(t), float(gz))
    for r in fl:
        fu.add_floor(float(r[0]), float(r[2]), float(r[3]), float(r[4]), float(r[5]))
    fu.process_until(math.inf)
    ekf = fu.ekf
    traj = np.array(fu.rows).reshape(-1, 9)
    return {"traj": traj, "n_floor": ekf.n_floor, "n_rejected": ekf.n_rejected, "n_gyro": ekf.n_gyro, "n_still": ekf.n_still,
            "n_floor_low_inliers": int(np.sum(fl[:, 5] < ekf.p.min_inliers)), "t0": lo, "t1": hi}


def floor_dead_reckoning(floor: np.ndarray, td: float = 0.0, t0: float = -math.inf, t1: float = math.inf) -> np.ndarray:
    """只用地板速度與轉速積分（對照組）：(t, x, y, θ)。"""
    m = (floor[:, 0] + td >= t0) & (floor[:, 0] + td <= t1)
    f = floor[m]
    th = np.concatenate([[0.0], np.cumsum(f[1:, 4] * np.diff(f[:, 0]))])
    dt = np.r_[np.diff(f[:, 0]), 0.0]
    dx = (f[:, 2] * np.cos(th) - f[:, 3] * np.sin(th)) * dt
    dy = (f[:, 2] * np.sin(th) + f[:, 3] * np.cos(th)) * dt
    return np.c_[f[:, 0] + td, np.r_[0.0, np.cumsum(dx)[:-1]], np.r_[0.0, np.cumsum(dy)[:-1]], th]


def align_se2(a: np.ndarray, b: np.ndarray) -> tuple[float, np.ndarray]:
    """把 b 轉到 a（2D 旋轉 + 平移，不縮放）的最小平方；回傳 (角度, 平移)。"""
    ma, mb = a.mean(0), b.mean(0)
    A, Bm = a - ma, b - mb
    ang = math.atan2(np.sum(Bm[:, 0] * A[:, 1] - Bm[:, 1] * A[:, 0]), np.sum(Bm[:, 0] * A[:, 0] + Bm[:, 1] * A[:, 1]))
    return ang, ma - rot2(mb, ang)


def compare_vio(traj: np.ndarray, est: np.ndarray, max_speed: float = 1.0) -> dict:
    """EKF 軌跡 vs VIO（estimate.tum）：同時段（VIO 發散前）2D 對齊後的位置差、路程比。"""
    t = est[:, 0]
    g = np.arange(max(t[0], traj[0, 0]), min(t[-1], traj[-1, 0]), 0.5)
    if len(g) < 4:
        return {}
    vio = np.c_[np.interp(g, t, est[:, 1]), np.interp(g, t, est[:, 2])]
    spd = np.linalg.norm(np.diff(vio, axis=0), axis=1) / 0.5
    bad = np.where(spd > max_speed)[0]
    n = int(bad[0]) + 1 if len(bad) else len(g)
    if n < 4:
        return {"vio_ok_s": round(float(g[n - 1] - g[0]), 1)}
    g, vio = g[:n], vio[:n]
    ekf = np.c_[np.interp(g, traj[:, 0], traj[:, 1]), np.interp(g, traj[:, 0], traj[:, 2])]
    ang, tr = align_se2(ekf, vio)
    v2 = np.array([rot2(v, ang) for v in vio]) + tr
    err = np.linalg.norm(v2 - ekf, axis=1)
    pe = float(np.linalg.norm(np.diff(ekf, axis=0), axis=1).sum())
    pv = float(np.linalg.norm(np.diff(vio, axis=0), axis=1).sum())
    return {"vio_ok_s": round(float(g[-1] - g[0]), 1), "ekf_path_m": round(pe, 2), "vio_path_m": round(pv, 2),
            "vio_ekf_path_ratio": round(pv / pe, 2) if pe > 0.05 else None,
            "aligned_err_rms_m": round(float(np.sqrt(np.mean(err ** 2))), 3), "aligned_err_max_m": round(float(err.max()), 3)}


def yaw_quat(th: np.ndarray) -> np.ndarray:
    return np.c_[np.zeros_like(th), np.zeros_like(th), np.sin(th / 2), np.cos(th / 2)]


def summarize(res: dict) -> dict:
    tr = res["traj"]
    d = np.linalg.norm(np.diff(tr[:, 1:3], axis=0), axis=1)
    return {"duration_s": round(float(tr[-1, 0] - tr[0, 0]), 1), "path_m": round(float(d.sum()), 2),
            "end_to_start_m": round(float(np.linalg.norm(tr[-1, 1:3] - tr[0, 1:3])), 2),
            "heading_change_deg": round(float(np.degrees(tr[-1, 3] - tr[0, 3])), 1),
            "gyro_bias_end": round(float(tr[-1, 7]), 4), "floor_used": res["n_floor"], "floor_still": res["n_still"], "floor_rejected": res["n_rejected"],
            "floor_low_inliers": res["n_floor_low_inliers"], "gyro_samples": res["n_gyro"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--floor", type=Path, help="預設 <run>/floor_odom.csv")
    ap.add_argument("--est", type=Path, help="VIO estimate.tum：取同一段時間，並輸出和 VIO 的比較")
    ap.add_argument("--start", type=float, help="錄影開頭起算（s）")
    ap.add_argument("--duration", type=float)
    ap.add_argument("--manifest", type=Path, help="car.json：相機時間差 camera.time_offset_s、鏡頭 yaw")
    ap.add_argument("--td", type=float, help="t_imu = t_cam + td（覆蓋 manifest）")
    ap.add_argument("--cam-yaw-deg", type=float, help="鏡頭相對車身的 yaw（覆蓋 manifest）")
    ap.add_argument("--out", type=Path, help="輸出資料夾（預設 <est 的資料夾> 或 <run>/floor_ekf）")
    a = ap.parse_args()
    man = json.loads(a.manifest.read_text()) if a.manifest else {}
    cam = man.get("camera", {})
    td = a.td if a.td is not None else cam.get("time_offset_s", 0.0)
    cam_yaw = math.radians(a.cam_yaw_deg if a.cam_yaw_deg is not None else (cam.get("rpy_in_base_deg") or [0, 0, 0])[2])
    floor = np.loadtxt(a.floor or a.run / "floor_odom.csv", delimiter=",", skiprows=1, ndmin=2)
    imu = np.load(a.run / "imu_gz_acc.npy")
    t0 = t1 = None
    est = None
    if a.est:
        est = np.loadtxt(a.est, ndmin=2)
        t0, t1 = float(est[0, 0]), float(est[-1, 0])
    elif a.start is not None:
        import yaml
        meta = yaml.safe_load((a.run / "bag" / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
        t0 = meta["starting_time"]["nanoseconds_since_epoch"] * 1e-9 + a.start
        t1 = t0 + a.duration if a.duration else None
    res = run_offline(floor, imu, td=td, cam_yaw=cam_yaw, t0=t0, t1=t1)
    tr = res["traj"]
    out = a.out or (a.est.parent if a.est else a.run / "floor_ekf")
    out.mkdir(parents=True, exist_ok=True)
    np.savetxt(out / "floor_ekf.tum", np.c_[tr[:, 0], tr[:, 1], tr[:, 2], np.zeros(len(tr)), yaw_quat(tr[:, 3])],
               fmt="%.6f")
    summ = {"td": td, "cam_yaw_deg": round(math.degrees(cam_yaw), 2), **summarize(res)}
    if est is not None:
        summ.update(compare_vio(tr, est))
    (out / "floor_ekf.json").write_text(json.dumps(summ, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False))
    return 0


def main_node() -> int:
    import rclpy
    from geometry_msgs.msg import TransformStamped
    from nav_msgs.msg import Odometry
    from rcl_interfaces.msg import ParameterDescriptor
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Imu
    from tf2_ros import TransformBroadcaster

    dyn = ParameterDescriptor(dynamic_typing=True)     # 命令列 reorder_s:=0 會被當成整數

    class FloorEkfNode(Node):
        def __init__(self) -> None:
            super().__init__("floor_ekf")
            man_path = self.declare_parameter("manifest", "").value
            man = json.loads(Path(man_path).read_text()) if man_path else {}
            cam = man.get("camera", {})
            self.td = float(cam.get("time_offset_s", 0.0))
            self.cam_yaw = math.radians((cam.get("rpy_in_base_deg") or [0, 0, 0])[2])
            self.reorder = float(self.declare_parameter("reorder_s", 0.8, dyn).value)
            self.pub_period = float(self.declare_parameter("publish_period_s", 0.05, dyn).value)
            self.tum = self.declare_parameter("tum", "").value
            self.odom_frame = self.declare_parameter("odom_frame", "floor_odom").value
            self.base_frame = self.declare_parameter("base_frame", "base_link").value
            self.tf = TransformBroadcaster(self) if self.declare_parameter("publish_tf", False).value else None
            self.fu: OrderedFusion | None = None
            self.last_pub = -math.inf
            self.n_floor_msgs = 0
            self.newest_imu = -math.inf
            self.delays: list[float] = []      # 地板量測（IMU 時間）比最新陀螺儀晚多少
            self.pub = self.create_publisher(Odometry, "/floor_ekf/odom", 20)
            qos = QoSProfile(depth=400, reliability=ReliabilityPolicy.RELIABLE)
            self.create_subscription(Imu, "/imu/data", self.on_imu, qos)
            self.create_subscription(Odometry, "/wheel/odom", self.on_floor, QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))
            self.get_logger().info(f"平面 EKF 就緒：td {self.td:+.4f} s、緩衝 {self.reorder:.2f} s、鏡頭 yaw {math.degrees(self.cam_yaw):.1f}°")

        @staticmethod
        def stamp(m) -> float:
            return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9

        def on_floor(self, m: Odometry) -> None:
            if self.fu is None:
                return
            tw = m.twist.twist
            self.fu.add_floor(self.stamp(m), tw.linear.x, tw.linear.y, tw.angular.z)
            self.delays.append(self.newest_imu - (self.stamp(m) + self.td))
            self.n_floor_msgs += 1

        def on_imu(self, m: Imu) -> None:
            t = self.stamp(m)
            if self.fu is None:
                self.fu = OrderedFusion(t0=t, td=self.td, cam_yaw=self.cam_yaw)
            self.newest_imu = max(self.newest_imu, t)
            self.fu.add_gyro(t, m.angular_velocity.z)
            self.fu.process_until(t - self.reorder)
            if t - self.last_pub >= self.pub_period:
                # 落後 reorder_s 的正式狀態 + 緩衝區已到的量測，推到最新陀螺儀時間；協方差用正式狀態的
                self.publish(t, self.fu.predict_ahead(t), self.fu.ekf.P)
                self.last_pub = t

        def publish(self, t: float, s: np.ndarray, P: np.ndarray) -> None:
            sec = int(t)
            o = Odometry()
            o.header.stamp.sec, o.header.stamp.nanosec = sec, int((t - sec) * 1e9)
            o.header.frame_id, o.child_frame_id = self.odom_frame, self.base_frame
            o.pose.pose.position.x, o.pose.pose.position.y = float(s[X]), float(s[Y])
            o.pose.pose.orientation.z, o.pose.pose.orientation.w = math.sin(s[TH] / 2), math.cos(s[TH] / 2)
            o.twist.twist.linear.x, o.twist.twist.linear.y, o.twist.twist.angular.z = float(s[VX]), float(s[VY]), float(s[W])
            pc = [0.0] * 36
            pc[0], pc[1], pc[6], pc[7] = P[X, X], P[X, Y], P[Y, X], P[Y, Y]
            pc[35], pc[5], pc[30] = P[TH, TH], P[X, TH], P[TH, X]
            pc[11], pc[31] = P[Y, TH], P[TH, Y]
            pc[14] = pc[21] = pc[28] = 1e6                 # z、roll、pitch 不估
            o.pose.covariance = [float(v) for v in pc]
            tc = [0.0] * 36
            tc[0], tc[7], tc[35] = P[VX, VX], P[VY, VY], P[W, W]
            tc[14] = tc[21] = tc[28] = 1e6
            o.twist.covariance = [float(v) for v in tc]
            self.pub.publish(o)
            if self.tf is not None:
                tfm = TransformStamped()
                tfm.header = o.header
                tfm.child_frame_id = self.base_frame
                tfm.transform.translation.x, tfm.transform.translation.y = o.pose.pose.position.x, o.pose.pose.position.y
                tfm.transform.rotation = o.pose.pose.orientation
                self.tf.sendTransform(tfm)

        def save(self) -> None:
            if self.fu is None:
                self.get_logger().info("沒有收到 IMU")
                return
            ekf = self.fu.ekf
            self.get_logger().info(f"地板訊息 {self.n_floor_msgs}、採用 {ekf.n_floor}（靜止 {ekf.n_still}）、門檻丟掉 {ekf.n_rejected}、"
                                   f"晚到丟掉 {self.fu.n_late}、陀螺儀 {ekf.n_gyro}、零點 {ekf.s[B]:+.4f}")
            if self.delays:
                d = np.array(self.delays)
                self.get_logger().info(f"地板量測比最新陀螺儀晚：中位 {np.median(d):.3f}、95% {np.percentile(d, 95):.3f}、最大 {d.max():.3f} s"
                                       f"（緩衝 {self.reorder:.2f} s）")
            if self.tum and self.fu.rows:
                tr = np.array(self.fu.rows)
                np.savetxt(self.tum, np.c_[tr[:, 0], tr[:, 1], tr[:, 2], np.zeros(len(tr)), yaw_quat(tr[:, 3])], fmt="%.6f")

    rclpy.init()
    node = FloorEkfNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, Exception):
        pass
    finally:
        node.save()
        try:
            node.destroy_node()
            rclpy.try_shutdown()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    import sys
    raise SystemExit(main_node() if "--ros-args" in sys.argv else main())
