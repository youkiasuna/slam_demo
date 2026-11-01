"""相機 ↔ IMU 的安裝角度與時間差（更新紀錄 062）：影像算出的相機轉速和陀螺儀比對，不需要棋盤格或 Kalibr。

做法：
1. 相鄰兩張影像追蹤特徵點（LK 光流），本質矩陣分解出相機旋轉 → 相機座標的平均角速度 ω_c；
2. 陀螺儀在同一段時間（加上時間差 td）的平均角速度 ω_b（車身軸）；
3. td：|ω_c| 和 |ω_b| 的相關最大（不需要先知道安裝角度）；
4. 安裝角度：ω_c = R_cb · ω_b，用 Kabsch 解 R_cb，去掉殘差最大的 20% 後再解一次；
5. 固定 R_cb 再細找 td（殘差最小）。

時間差的定義和 OpenVINS / Kalibr 相同：t_imu = t_cam + td。td < 0 表示影像時間戳比實際曝光晚（瀏覽器不支援 captureTime 時，phone/static/index.html 用畫面到達時間）。
寫進 car.yaml 的 camera.time_offset_s，make_openvins_config.py 會放進 timeshift_cam_imu 當初值，OpenVINS 仍會線上微調。

激勵：平常開車幾乎只有繞 z 軸的轉動，這時只能定出「車身 z 軸在相機裡朝哪裡」，也就是相機的俯仰（pitch）與側傾（roll），
相機的 yaw 沿用 car.yaml。要三軸都定，錄影時把車子拿在手上，對著有紋理的地方慢慢繞三個軸轉（各 3–5 次、30–60 s）。

  pixi run python hw/calib_cam_imu.py --run outputs/real/<run> [--write]
  pixi run python hw/calib_cam_imu.py --bag <bag> --manifest <car.json 或 world.json>
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
from frames import R_BASE_OPTICAL, rot_rpy  # noqa: E402

MIN_TRACKS = 40
MIN_FLOW_PX = 0.4        # 中位光流太小（停著）時本質矩陣不穩，跳過
MAX_FRAME_ROT = 0.25     # 相鄰兩張轉超過 0.25 rad（20 Hz 時 5 rad/s）是本質矩陣分解錯解（模擬錄影往前直走時出現過），丟掉
TD_RANGE_S = 0.3


def gray_of(msg) -> np.ndarray:
    ch = {"mono8": 1, "rgb8": 3, "bgr8": 3}.get(msg.encoding)
    if ch is None:
        raise ValueError(f"不支援的影像格式 {msg.encoding}")
    img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, ch)
    return img[:, :, 0] if ch == 1 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY if msg.encoding == "rgb8" else cv2.COLOR_BGR2GRAY)


def rotvec(r: np.ndarray) -> np.ndarray:
    return cv2.Rodrigues(r)[0].ravel()


def frame_rotation(g0: np.ndarray, g1: np.ndarray, k: np.ndarray) -> np.ndarray | None:
    """相機從 g0 到 g1 的旋轉（以 g0 的相機座標表示的旋轉向量，rad）；特徵不夠或幾乎沒動時 None。"""
    p0 = cv2.goodFeaturesToTrack(g0, 400, 0.01, 8)
    if p0 is None or len(p0) < MIN_TRACKS:
        return None
    p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, winSize=(21, 21), maxLevel=3)
    back, st2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, winSize=(21, 21), maxLevel=3)
    ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm((back - p0).reshape(-1, 2), axis=1) < 0.5)
    a, b = p0.reshape(-1, 2)[ok], p1.reshape(-1, 2)[ok]
    if len(a) < MIN_TRACKS or np.median(np.linalg.norm(b - a, axis=1)) < MIN_FLOW_PX:
        return None
    e, mask = cv2.findEssentialMat(a, b, k, cv2.RANSAC, 0.999, 1.0)
    if e is None or e.shape != (3, 3) or mask.sum() < MIN_TRACKS:
        return None
    _, r, _, _ = cv2.recoverPose(e, a, b, k, mask=mask)
    rv = rotvec(r.T)       # recoverPose：x1 = R x0 + t，相機本身的旋轉是 Rᵀ
    return rv if np.linalg.norm(rv) < MAX_FRAME_ROT else None


def visual_rates(bag: Path, topic: str, k: np.ndarray, start_s: float, duration_s: float, cam_shift_s: float = 0.0):
    """回傳 (t0, t1, ω_c)：每對相鄰影像的時間區間與相機座標的平均角速度。"""
    from bag_utils import read_messages, stamp_s
    out, prev, t_first = [], None, None
    for _, msg in read_messages(bag, [topic]):
        t = stamp_s(msg) + cam_shift_s
        t_first = t if t_first is None else t_first
        if t - t_first < start_s:
            continue
        if duration_s > 0 and t - t_first > start_s + duration_s:
            break
        g = gray_of(msg)
        if prev is not None and t > prev[0]:
            rv = frame_rotation(prev[1], g, k)
            if rv is not None:
                out.append((prev[0], t, rv / (t - prev[0])))
        prev = (t, g)
    if not out:
        raise RuntimeError("沒有任何一對影像算得出旋轉（特徵太少或車子沒動）")
    t0, t1, w = (np.array(x) for x in zip(*out))
    return t0, t1, w


def gyro_cumulative(bag: Path, topic: str):
    from bag_utils import read_messages, stamp_s
    t, w = [], []
    for _, msg in read_messages(bag, [topic]):
        t.append(stamp_s(msg))
        av = msg.angular_velocity
        w.append((av.x, av.y, av.z))
    t, w = np.array(t), np.array(w)
    order = np.argsort(t)
    t, w = t[order], w[order]
    cum = np.vstack([np.zeros(3), np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(t)[:, None], axis=0)])
    return t, cum


def gyro_means(tg: np.ndarray, cum: np.ndarray, t0: np.ndarray, t1: np.ndarray, td: float) -> np.ndarray:
    """每段 [t0 + td, t1 + td] 的平均角速度（陀螺儀積分相減）。"""
    a = np.stack([np.interp(t0 + td, tg, cum[:, i]) for i in range(3)], axis=1)
    b = np.stack([np.interp(t1 + td, tg, cum[:, i]) for i in range(3)], axis=1)
    return (b - a) / (t1 - t0)[:, None]


def kabsch(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """dst ≈ R · src 的最小平方旋轉。"""
    u, _, vt = np.linalg.svd(dst.T @ src)
    d = np.sign(np.linalg.det(u @ vt))
    return u @ np.diag([1, 1, d]) @ vt


def align_axis(src_axis: np.ndarray, dst_axis: np.ndarray, r_prior: np.ndarray) -> np.ndarray:
    """只有一個軸可觀時：在 r_prior 上加最小的修正，讓 r · src_axis 對齊 dst_axis。"""
    a = r_prior @ (src_axis / np.linalg.norm(src_axis))
    b = dst_axis / np.linalg.norm(dst_axis)
    v, c = np.cross(a, b), float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-9:
        return r_prior
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return (np.eye(3) + vx + vx @ vx / (1 + c)) @ r_prior


def rpy_of(r: np.ndarray) -> tuple[float, float, float]:
    """R = Rz(yaw) Ry(pitch) Rx(roll) 的反解（度）。"""
    pitch = math.asin(max(-1.0, min(1.0, -r[2, 0])))
    return (math.degrees(math.atan2(r[2, 1], r[2, 2])), math.degrees(pitch), math.degrees(math.atan2(r[1, 0], r[0, 0])))


def estimate(t0, t1, wc, tg, cum, r_cb_prior: np.ndarray, full_ratio: float = 0.15) -> dict:
    mag_c = np.linalg.norm(wc, axis=1)
    tds = np.arange(-TD_RANGE_S, TD_RANGE_S + 1e-9, 0.002)
    corr = [np.corrcoef(mag_c, np.linalg.norm(gyro_means(tg, cum, t0, t1, td), axis=1))[0, 1] for td in tds]
    td = float(tds[int(np.nanargmax(corr))])
    wb = gyro_means(tg, cum, t0, t1, td)
    # 激勵：陀螺儀角速度的主軸；第二大的奇異值太小表示只有一個軸在轉（平面行駛）
    sv = np.linalg.svd(wb, compute_uv=False)
    full = sv[1] / sv[0] > full_ratio
    keep = np.ones(len(wc), bool)
    for _ in range(3):
        if full:
            r_cb = kabsch(wb[keep], wc[keep])
        else:
            # 只有一個軸在轉：ω_b ≈ s·a_b、ω_c ≈ s·a_c，用同一組 s 擬合 a_c（正負號自然一致）
            axis_b = np.linalg.svd(wb[keep], full_matrices=False)[2][0]
            s = wb[keep] @ axis_b
            axis_c = (s @ wc[keep]) / (s @ s)
            r_cb = align_axis(axis_b, axis_c, r_cb_prior)
        res = np.linalg.norm(wc - wb @ r_cb.T, axis=1)
        keep = res <= np.quantile(res, 0.8)
        # 固定 R 細找 td
        fine = np.arange(td - 0.02, td + 0.02 + 1e-9, 0.0005)
        cost = [np.median(np.linalg.norm(wc[keep] - gyro_means(tg, cum, t0[keep], t1[keep], x) @ r_cb.T, axis=1)) for x in fine]
        td = float(fine[int(np.argmin(cost))])
        wb = gyro_means(tg, cum, t0, t1, td)
    res = np.linalg.norm(wc - wb @ r_cb.T, axis=1)
    return {"td": td, "r_cb": r_cb, "full": bool(full), "excitation_sv": sv.tolist(), "pairs": len(wc),
            "corr_max": float(np.nanmax(corr)), "residual_median": float(np.median(res)),
            "rate_rms": float(np.sqrt(np.mean(np.sum(wb ** 2, axis=1))))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, help="run_real.sh 的錄影資料夾（bag + car/car.json）")
    parser.add_argument("--bag", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--image-topic", default="/camera/image_raw")
    parser.add_argument("--imu-topic", default="/imu/data")
    parser.add_argument("--start", type=float, default=0.0, help="從錄影第幾秒開始")
    parser.add_argument("--duration", type=float, default=0.0, help="只用這麼多秒（0：全部）")
    parser.add_argument("--cam-shift-s", type=float, default=0.0, help="測試用：影像時間戳先加這個值（驗證 td 找得回來）")
    parser.add_argument("--car", type=Path, default=ROOT / "hw" / "car.yaml")
    parser.add_argument("--write", action="store_true", help="把結果寫回 --car（camera.rpy_in_base_deg、camera.time_offset_s）")
    parser.add_argument("--out", type=Path, help="結果 JSON（預設 <run>/calib_cam_imu.json）")
    args = parser.parse_args()
    bag = args.bag or (args.run / "bag")
    manifest_path = args.manifest or (args.run / "car" / "car.json")
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    cam = m["camera"]
    k = np.array([[cam["fx"], 0, cam["cx"]], [0, cam["fy"], cam["cy"]], [0, 0, 1]])
    rpy0 = cam.get("rpy_in_base_deg") or [0.0, cam.get("pitch_deg", 0.0), 0.0]
    r_bc_prior = rot_rpy(*(math.radians(v) for v in rpy0)) @ R_BASE_OPTICAL     # 光學座標 → 車身

    t0, t1, wc = visual_rates(bag, args.image_topic, k, args.start, args.duration, args.cam_shift_s)
    tg, cum = gyro_cumulative(bag, args.imu_topic)
    r = estimate(t0, t1, wc, tg, cum, r_bc_prior.T)
    r_link = r["r_cb"].T @ R_BASE_OPTICAL.T
    rpy = rpy_of(r_link)
    diff = math.degrees(np.linalg.norm(rotvec(r["r_cb"] @ r_bc_prior)))   # 估計與原本設定之間的角度
    result = {"time_offset_s": round(r["td"], 4), "rpy_in_base_deg": [round(v, 2) for v in rpy],
              "rpy_prior_deg": rpy0, "change_from_prior_deg": round(diff, 2),
              "all_axes_observable": r["full"], "pairs": r["pairs"], "corr_max": round(r["corr_max"], 3),
              "residual_median_rad_s": round(r["residual_median"], 4), "gyro_rms_rad_s": round(r["rate_rms"], 3),
              "excitation_singular_values": [round(v, 2) for v in r["excitation_sv"]]}
    if not r["full"]:
        result["note"] = "只有一個軸有轉動：roll / pitch 由轉軸方向定出，yaw 沿用 car.yaml"
    warn = []
    if r["corr_max"] < 0.8:
        warn.append(f"|ω| 相關只有 {r['corr_max']:.2f}（< 0.8）：轉動太少或影像特徵不夠，時間差不可靠")
    if r["residual_median"] > 0.05:
        warn.append(f"殘差中位 {r['residual_median']:.3f} rad/s（> 0.05）：檢查相機內參或 IMU 軸向")
    result["warnings"] = warn
    out = args.out or ((args.run / "calib_cam_imu.json") if args.run else None)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if out:
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.write:
        if warn:
            print("有警告，不寫入 car.yaml（確認後可手動填）", file=sys.stderr)
            return 1
        from hw.car_yaml import update_car_yaml
        update_car_yaml(args.car, {"camera.rpy_in_base_deg": result["rpy_in_base_deg"], "camera.time_offset_s": result["time_offset_s"]})
        print(f"已寫入 {args.car}（舊檔 {args.car}.bak）；記得重跑 hw/make_car_manifest.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
