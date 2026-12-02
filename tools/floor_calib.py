"""地板自我校正鏡頭角度（078）：只用畫面裡的地板 + 陀螺儀 z，估地板里程用的鏡頭 roll / pitch / yaw（camera.floor_rpy_deg）。

為什麼不用 hw/calib_cam_imu.py 的角度：它假設 IMU = 車身，晶片傾斜會被算進鏡頭角度（075：11-24 量到仰 10.4–11.3°，地板投影顯示約 3°）；
car.yaml 的 roll −1.22° 算進地板投影時直走側向偏差 −1.3% → −5%。這裡每個角度各用一個只受它影響的量：

  roll ：直線前進 / 倒退時「地板轉速 − 陀螺儀」對前進速度的斜率（rad/m）。roll 錯了，直走也會算出假轉動，前進和倒退正負相反；
         11-24 A 段這個斜率幾乎不受 pitch 影響
  pitch：轉彎時地板轉角 / 陀螺儀轉角 = 1 / gyro_scale（陀螺儀比例誤差，預設 1；有畫面參考時給，例如 11-24 A 段 0.986）。
         pitch 每差 1°，比例差約 3.7%、速度差約 4%
  yaw  ：直走時側向 / 前進速度的中位數（不影響轉速）
鏡頭高度只影響整體尺度，這裡量不到（要捲尺或已知距離）。

錄影建議：靜止 3 s → 直線前進、倒退各幾次（每次 1 m 以上）→ 原地左右轉各幾圈。地板要有紋理、鏡頭前 2 m 內看得到地板。

  python tools/floor_calib.py --bag outputs/real/<run>/bag [--manifest <run>/car/car.json] [--start 秒 --duration 秒]
                              [--gyro-scale 1.0] [--out <run>/floor_calib.json] [--write hw/car.yaml]
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from floor_odom import FloorGeometry


def track_pairs(frames, v_top: int, min_points: int = 30) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """frames：[(灰階, 時間)]。相鄰畫面 LK 正反向追蹤地板點（同 floor_odom）；回傳 p0, p1, pair_id, (t0, t1)。"""
    P0, P1, PID, TT, prev, mask = [], [], [], [], None, None
    for img, ts in frames:
        if mask is None:
            h, w = img.shape
            mask = np.zeros_like(img)
            mask[min(max(v_top, 0), h - 1):h - 10, 20:w - 20] = 255
        if prev is not None and 0 < ts - prev[1] <= 0.3:
            p0 = cv2.goodFeaturesToTrack(prev[0], 300, 0.01, 8, mask=mask)
            if p0 is not None and len(p0) >= min_points:
                p1, ok, _ = cv2.calcOpticalFlowPyrLK(prev[0], img, p0, None, winSize=(21, 21), maxLevel=3)
                pb, okb, _ = cv2.calcOpticalFlowPyrLK(img, prev[0], p1, None, winSize=(21, 21), maxLevel=3)
                good = (ok[:, 0] == 1) & (okb[:, 0] == 1) & (np.linalg.norm(pb - p0, axis=2)[:, 0] < 0.5) \
                    & (p1[:, 0, 1] > v_top - 10)
                if good.sum() >= min_points:
                    P0.append(p0[good, 0])
                    P1.append(p1[good, 0])
                    PID.append(np.full(int(good.sum()), len(TT)))
                    TT.append((prev[1], ts))
        prev = (img, ts)
    if not TT:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0, dtype=int), np.zeros((0, 2))
    return np.concatenate(P0), np.concatenate(P1), np.concatenate(PID), np.array(TT)


def floor_steps(g: FloorGeometry, p0, p1, pid, tt, max_range: float = 2.0, ransac_m: float = 0.01, min_inliers: int = 30) -> np.ndarray:
    """快取的追蹤在幾何 g 下算地板里程（同 FloorOdometry.update）：(t_mid, dt, v_fwd, v_lat, ω)。"""
    A, B = g.to_ground(p0), g.to_ground(p1)
    starts = np.r_[0, np.where(np.diff(pid))[0] + 1] if len(pid) else np.zeros(0, dtype=int)
    ends = np.r_[starts[1:], len(pid)] if len(pid) else starts
    rows = []
    for s, e in zip(starts, ends):
        t0, t1 = tt[pid[s]]
        a, b = A[s:e], B[s:e]
        keep = np.isfinite(a).all(1) & np.isfinite(b).all(1) & (a[:, 0] < max_range) & (b[:, 0] < max_range)
        if keep.sum() < min_inliers:
            continue
        m, inl = cv2.estimateAffinePartial2D(a[keep].astype(np.float32), b[keep].astype(np.float32), method=cv2.RANSAC,
                                             ransacReprojThreshold=ransac_m)
        if m is None or int(inl.sum()) < min_inliers:
            continue
        phi = -math.atan2(m[1, 0], m[0, 0])
        c, si = math.cos(phi), math.sin(phi)
        tx, ty = -(c * m[0, 2] - si * m[1, 2]), -(si * m[0, 2] + c * m[1, 2])
        dt = t1 - t0
        w = phi / dt
        rows.append(((t0 + t1) / 2, dt, tx / dt + w * g.cam_y, ty / dt - w * g.cam_x, w))
    return np.array(rows).reshape(-1, 5)


def gyro_rates(imu: np.ndarray, t_mid: np.ndarray, dt: np.ndarray, td: float, bias: float, scale: float = 1.0) -> np.ndarray:
    """每對畫面期間的平均陀螺儀轉速（扣零點、除以比例；時間換成 IMU 時間）。"""
    cg = np.concatenate([[0.0], np.cumsum(0.5 * (imu[1:, 1] + imu[:-1, 1]) * np.diff(imu[:, 0]))])
    a = np.interp(t_mid + td + dt / 2, imu[:, 0], cg)
    b = np.interp(t_mid + td - dt / 2, imu[:, 0], cg)
    return ((a - b) / dt - bias) / scale


def metrics(f: np.ndarray, gz: np.ndarray, straight_w: float = 0.05, move_v: float = 0.05, turn_w: float = 0.3) -> dict:
    """roll：直走（陀螺儀 |ω| < straight_w、|v| > move_v）時（地板 − 陀螺儀）轉速對前進速度的斜率；
    pitch：轉彎（|陀螺儀| > turn_w）時地板 / 陀螺儀轉速的最小平方比例；yaw：直走時側向 / 前進的中位數。"""
    v, lat, w = f[:, 2], f[:, 3], f[:, 4]
    st = (np.abs(gz) < straight_w) & (np.abs(v) > move_v)
    tr = np.abs(gz) > turn_w
    out = {"n_straight": int(st.sum()), "n_turn": int(tr.sum())}
    if st.sum() >= 20:
        out["spurious_slope"] = float(np.sum((w[st] - gz[st]) * v[st]) / np.sum(v[st] ** 2))
        out["lat_ratio"] = float(np.median(lat[st] / v[st]))
    if tr.sum() >= 20:
        out["turn_ratio"] = float(np.sum(w[tr] * gz[tr]) / np.sum(gz[tr] ** 2))
    return out


def _root(xs, ys, target: float = 0.0) -> float | None:
    """y(x) 線性內插找 y = target（取第一個變號區間）。"""
    for x0, x1, y0, y1 in zip(xs[:-1], xs[1:], ys[:-1], ys[1:]):
        if (y0 - target) * (y1 - target) <= 0 and y1 != y0:
            return float(x0 + (target - y0) * (x1 - x0) / (y1 - y0))
    return None


def calibrate(base: FloorGeometry, tracks, imu: np.ndarray, td: float = 0.0, gyro_scale: float = 1.0,
              roll_grid=np.arange(-3.0, 3.01, 0.5), pitch_grid=np.arange(-8.0, 3.01, 0.5)) -> dict:
    """依序估 roll（在原本 pitch 下）→ pitch（在新 roll 下）→ yaw。角度單位度（URDF rpy，和 camera.floor_rpy_deg 一致）。"""
    p0, p1, pid, tt = tracks
    pitch0 = -math.degrees(base.pitch_up)
    # 陀螺儀零點：名目幾何下地板靜止的畫面對
    f0 = floor_steps(base, p0, p1, pid, tt)
    g_raw = gyro_rates(imu, f0[:, 0], f0[:, 1], td, 0.0)
    still = (np.abs(f0[:, 2]) < 0.005) & (np.abs(f0[:, 4]) < 0.005)
    bias = float(np.median(g_raw[still])) if still.sum() >= 10 else 0.0

    def eval_at(roll: float, pitch: float, yaw: float = 0.0) -> dict:
        g = replace(base, pitch_up=math.radians(-pitch), roll=math.radians(roll), yaw=math.radians(yaw))
        f = floor_steps(g, p0, p1, pid, tt)
        return metrics(f, gyro_rates(imu, f[:, 0], f[:, 1], td, bias, gyro_scale))

    res: dict = {"gyro_bias": round(bias, 5), "gyro_still_pairs": int(still.sum()), "gyro_scale": gyro_scale}

    def solve_roll(pitch: float, grid) -> tuple[float | None, list]:
        ms = [eval_at(r, pitch) for r in grid]
        return _root(list(grid), [m.get("spurious_slope", np.nan) for m in ms]), ms

    def solve_pitch(roll: float, grid) -> tuple[float | None, list]:
        ms = [eval_at(roll, p) for p in grid]
        return _root(list(grid), [m.get("turn_ratio", np.nan) for m in ms], 1.0), ms

    roll, rs = solve_roll(pitch0, roll_grid)
    res["roll_curve"] = [[round(float(r), 2), round(m.get("spurious_slope", float("nan")), 5)] for r, m in zip(roll_grid, rs)]
    if roll is None:
        res["error"] = "直走時的假轉動在 roll 範圍內沒有變號（直走段太少或範圍不夠）"
        return res
    pitch, ps = solve_pitch(roll, pitch_grid)
    res["pitch_curve"] = [[round(float(p), 2), round(m.get("turn_ratio", float("nan")), 4)] for p, m in zip(pitch_grid, ps)]
    if pitch is None:
        res["error"] = "轉彎比例在 pitch 範圍內沒有到 1（轉彎太少或範圍不夠）"
        res["roll_deg"] = round(roll, 2)
        return res
    # roll 的假轉動斜率和 pitch 有一點關係，yaw 又對 roll 很敏感（合成測試：roll 差 1° → 側向 / 前進差 0.075，約 4° yaw），
    # 所以 roll / pitch 在附近細格子交替再解兩輪
    for _ in range(2):
        r2, _ = solve_roll(pitch, roll + np.arange(-0.5, 0.51, 0.25))
        roll = r2 if r2 is not None else roll
        p2, _ = solve_pitch(roll, pitch + np.arange(-1.0, 1.01, 0.5))
        pitch = p2 if p2 is not None else pitch
    m = eval_at(roll, pitch)
    # 鏡頭往左偏 ψ 時，直走在鏡頭的地面座標是 (v cosψ, −v sinψ) → 側向 / 前進 = −tan ψ
    yaw = -math.degrees(math.atan(m["lat_ratio"])) if "lat_ratio" in m else 0.0
    final = eval_at(roll, pitch, yaw)
    res.update({"roll_deg": round(roll, 2), "pitch_deg": round(pitch, 2), "yaw_deg": round(yaw, 2),
                "floor_rpy_deg": [round(roll, 2), round(pitch, 2), round(yaw, 2)],
                "check": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in final.items()},
                "before": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in eval_at(0.0, pitch0).items()}})
    return res


def iter_bag(bag: Path, start: float, duration: float, imu_out: list):
    """邊讀邊產生 (灰階畫面, 時間)，IMU (t, gz) 加到 imu_out（不把畫面全部留在記憶體：285 s 約 1.3 GB）。"""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Image, Imu

    from floor_odom import to_gray
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id="mcap"), rosbag2_py.ConverterOptions("cdr", "cdr"))
    t0 = r.get_metadata().starting_time.nanoseconds
    r.set_filter(rosbag2_py.StorageFilter(topics=["/camera/image_raw", "/imu/data"]))
    if start > 0:
        r.seek(int(t0 + start * 1e9))
    stop = t0 + (start + duration) * 1e9 if duration > 0 else float("inf")
    while r.has_next():
        topic, raw, tn = r.read_next()
        if tn > stop:
            break
        if topic == "/imu/data":
            m = deserialize_message(raw, Imu)
            imu_out.append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, m.angular_velocity.z))
        else:
            m = deserialize_message(raw, Image)
            yield to_gray(m), m.header.stamp.sec + m.header.stamp.nanosec * 1e-9


def write_car_yaml(path: Path, rpy: list[float], note: str) -> None:
    """hw/car.yaml 的 camera: 區塊裡寫 / 換 floor_rpy_deg 一行（保留註解）。"""
    lines = path.read_text(encoding="utf-8").splitlines()
    new = f"  floor_rpy_deg: [{rpy[0]}, {rpy[1]}, {rpy[2]}]   # {note}"
    i_cam = next(i for i, ln in enumerate(lines) if ln.startswith("camera:"))
    end = next((i for i in range(i_cam + 1, len(lines)) if lines[i] and not lines[i].startswith((" ", "#"))), len(lines))
    for i in range(i_cam + 1, end):
        if lines[i].lstrip().startswith("floor_rpy_deg:"):
            lines[i] = new
            break
    else:
        j = next(i for i in range(i_cam + 1, end) if lines[i].lstrip().startswith("rpy_in_base_deg:"))
        while j + 1 < end and lines[j + 1].startswith(" " * 20) and lines[j + 1].lstrip().startswith("#"):
            j += 1
        lines.insert(j + 1, new)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bag", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, help="預設 <bag>/../car/car.json")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=0.0)
    ap.add_argument("--gyro-scale", type=float, default=1.0, help="陀螺儀量到的 / 真的轉速（有畫面參考時給；預設 1）")
    ap.add_argument("--out", type=Path, help="預設 <bag>/../floor_calib.json")
    ap.add_argument("--write", type=Path, help="把 floor_rpy_deg 寫進這個 car.yaml")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    cv2.setNumThreads(a.threads)
    man_path = a.manifest or a.bag.parent / "car" / "car.json"
    man = json.loads(man_path.read_text())
    base = FloorGeometry.from_manifest({**man, "camera": {k: v for k, v in man["camera"].items() if k != "floor_rpy_deg"}})
    imu_list: list = []
    tracks = track_pairs(iter_bag(a.bag, a.start, a.duration, imu_list), int(base.horizon_v + 60))
    imu = np.array(imu_list)
    imu = imu[np.argsort(imu[:, 0])]
    res = calibrate(base, tracks, imu, td=man["camera"].get("time_offset_s", 0.0), gyro_scale=a.gyro_scale)
    res.update({"bag": str(a.bag), "start": a.start, "duration": a.duration, "pairs": int(len(tracks[3]))})
    out = a.out or a.bag.parent / "floor_calib.json"
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if not k.endswith("_curve")}, ensure_ascii=False))
    if a.write and "floor_rpy_deg" in res:
        write_car_yaml(a.write, res["floor_rpy_deg"], f"tools/floor_calib.py（{a.bag.parent.name}，陀螺儀比例 {a.gyro_scale}）")
        print(f"已寫入 {a.write}")
    return 0 if "floor_rpy_deg" in res else 1


if __name__ == "__main__":
    raise SystemExit(main())
