"""MPU6050 的雜訊參數與軸向（更新紀錄 062），都從 run_real.sh 的錄影（/imu/data）算。

noise：Allan 偏差。車子開機放著不動（不要碰桌子），錄 20 分鐘以上（`RECORD_ONLY=1`，手機可以不開）。
  白雜訊密度 N 取斜率 −1/2 段在 τ = 1 s 的值；random walk K 取斜率 +1/2 段（錄影太短沒出現時，
  用曲線最低點的切線估上限，偏大對濾波器比較安全）。建議值 = 估計 × --inflate（預設 3，倍數沒有量測依據：靜止錄影量不到馬達震動，之後依實車 VIO 結果調）。

axes：檢查 car.yaml 的 imu.axes 有沒有設對。錄影開頭靜止 3 s → 遙控直線前進 1 s → 停 → 原地左轉幾秒
  （/cmd_vel 也在錄影裡，用來切段）。靜止時加速度計朝上（+z）、前進起步時加速度朝前（+x）、左轉時陀螺儀 z 為正。
  錄影裡的 /imu/data 已經套用目前的 axes，所以算出來的是「還要再怎麼轉」，結果和目前的設定合成後給新的 axes 字串。

  pixi run python hw/calib_imu.py noise --run outputs/real/<run> [--write]
  pixi run python hw/calib_imu.py axes --run outputs/real/<run> [--write]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
from hw.esp32_bridge import parse_axes  # noqa: E402

GRAVITY = 9.80665
AXIS_NAMES = "xyz"


# --- Allan 偏差 ------------------------------------------------------------------

def allan_deviation(rate: np.ndarray, fs: float, points: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """重疊 Allan 偏差。rate：等間隔取樣的角速度或加速度（一軸）。回傳 (τ, σ)。"""
    theta = np.concatenate([[0.0], np.cumsum(rate)]) / fs
    n = len(rate)
    ms = np.unique(np.logspace(0, math.log10(max(1, n // 9)), points).astype(int))
    taus, sig = [], []
    for m in ms:
        d = theta[2 * m:] - 2 * theta[m:-m] + theta[:-2 * m]
        tau = m / fs
        taus.append(tau)
        sig.append(math.sqrt(np.mean(d ** 2) / (2 * tau ** 2)))
    return np.array(taus), np.array(sig)


def noise_params(tau: np.ndarray, sig: np.ndarray) -> dict:
    """白雜訊密度 N、random walk K、bias 不穩定度 B（最低點 / 0.664）。

    σ² = N²/τ + c + K²τ/3 對整條曲線做相對誤差的最小平方（只看單一斜率點時，長 τ 的點太少，K 會差到一倍）。
    K 那項擬合不出來（錄影太短）時，用曲線最低點的 +1/2 切線當上限（偏大對濾波器比較安全）。"""
    s2 = sig ** 2
    # 相對誤差加權，再乘 1/√τ：τ 越長叢集越少、σ² 的相對不確定度 ∝ √τ（不加權時長 τ 的起伏會把白雜訊壓低 5–10%）
    wt = 1 / np.sqrt(tau / tau[0])
    design = np.stack([1 / tau, np.ones_like(tau), tau / 3], axis=1) / s2[:, None] * wt[:, None]
    cols = [0, 1, 2]
    while True:
        coef = np.linalg.lstsq(design[:, cols], wt, rcond=None)[0]
        if (coef >= 0).all() or len(cols) == 1:
            break
        cols.pop(int(np.argmin(coef)))    # 負的係數沒有物理意義，拿掉那一項重擬
    full = dict(zip(cols, coef))
    n = math.sqrt(max(full.get(0, 0.0), 0.0))
    j_min = int(np.argmin(sig))
    k_fit = math.sqrt(max(full.get(2, 0.0), 0.0))
    k_bound = float(sig[j_min] * math.sqrt(3 / tau[j_min]))
    if k_fit > 0 and tau[-1] > 3 * tau[j_min]:
        k, k_source = min(k_fit, k_bound), "擬合"
    else:
        k, k_source = k_bound, "上限（錄影不夠長，沒看到 +1/2 段）"
    return {"white_noise_density": n, "random_walk": k, "random_walk_source": k_source,
            "bias_instability": float(sig[j_min] / 0.664), "tau_min_s": float(tau[j_min])}


def read_imu(bag: Path, topic: str = "/imu/data") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from bag_utils import read_messages, stamp_s
    t, a, w = [], [], []
    for _, msg in read_messages(bag, [topic]):
        t.append(stamp_s(msg))
        la, av = msg.linear_acceleration, msg.angular_velocity
        a.append((la.x, la.y, la.z))
        w.append((av.x, av.y, av.z))
    t, a, w = np.array(t), np.array(a), np.array(w)
    order = np.argsort(t)
    return t[order], a[order], w[order]


def cmd_noise(args) -> int:
    t, a, w = read_imu(args.bag, args.imu_topic)
    if args.skip_s > 0:
        keep = t >= t[0] + args.skip_s
        t, a, w = t[keep], a[keep], w[keep]
    span = t[-1] - t[0]
    fs = (len(t) - 1) / span
    # 時間戳不均勻（WiFi 批次）不影響：Allan 用取樣序號，取樣率用平均
    gaps = np.diff(t)
    warn = []
    if span < 600:
        warn.append(f"錄影只有 {span / 60:.1f} 分鐘：random walk 只能估上限，建議 20 分鐘以上")
    moving = np.abs(w - np.median(w, axis=0)).max(axis=1) > 0.05
    if moving.mean() > 0.001:
        warn.append(f"{100 * moving.mean():.1f}% 的取樣角速度超過 0.05 rad/s：車子被碰到或在動，結果偏大")
    res = {"duration_s": round(span, 1), "rate_hz": round(fs, 1), "max_gap_s": round(float(gaps.max()), 4),
           "gravity_m_s2": round(float(np.linalg.norm(a.mean(axis=0))), 4),
           "gyro_bias_rad_s": [round(float(v), 5) for v in w.mean(axis=0)], "axes": {}}
    per = {"gyro": [], "accel": []}
    curves = {}
    for name, data in (("gyro", w), ("accel", a)):
        for i in range(3):
            tau, sig = allan_deviation(data[:, i] - data[:, i].mean(), fs)
            p = noise_params(tau, sig)
            per[name].append(p)
            res["axes"][f"{name}_{AXIS_NAMES[i]}"] = {k: (round(v, 8) if isinstance(v, float) else v) for k, v in p.items()}
            curves[f"{name}_{AXIS_NAMES[i]}"] = {"tau": tau.tolist(), "sigma": sig.tolist()}
    est = {
        "gyro_noise_density": max(p["white_noise_density"] for p in per["gyro"]),
        "accel_noise_density": max(p["white_noise_density"] for p in per["accel"]),
        "gyro_random_walk": max(p["random_walk"] for p in per["gyro"]),
        "accel_random_walk": max(p["random_walk"] for p in per["accel"]),
    }
    car = yaml.safe_load(args.car.read_text(encoding="utf-8"))
    res["estimate_max_over_axes"] = {k: float(f"{v:.3g}") for k, v in est.items()}
    res["recommended"] = {k: float(f"{v * args.inflate:.3g}") for k, v in est.items()}
    res["current_car_yaml"] = {k: car["imu"][k] for k in est}
    res["inflate"] = args.inflate
    if abs(res["gravity_m_s2"] - GRAVITY) > 0.15:
        warn.append(f"重力量到 {res['gravity_m_s2']:.3f} m/s²（應為 9.807）：加速度計比例或零點偏，OpenVINS 可用 OV_ACCEL_SCALE 補")
    res["warnings"] = warn
    out = args.out or (args.run / "calib_imu_noise.json" if args.run else None)
    print(json.dumps({k: v for k, v in res.items() if k != "axes"}, indent=2, ensure_ascii=False))
    if out:
        out.write_text(json.dumps({**res, "curves": curves}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        plot_allan(curves, out.with_suffix(".png"))
    if args.write:
        from hw.car_yaml import update_car_yaml
        update_car_yaml(args.car, {f"imu.{k}": v for k, v in res["recommended"].items()})
        print(f"已寫入 {args.car}（舊檔 .bak）；記得重跑 hw/make_car_manifest.py")
    return 0


def plot_allan(curves: dict, path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, name in zip(axes, ("gyro", "accel")):
        for i in range(3):
            c = curves[f"{name}_{AXIS_NAMES[i]}"]
            ax.loglog(c["tau"], c["sigma"], label=AXIS_NAMES[i])
        ax.set_title(f"{name} Allan deviation")
        ax.set_xlabel("tau (s)")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


# --- 軸向 ------------------------------------------------------------------------

def axes_matrix(spec: str) -> np.ndarray:
    m = np.zeros((3, 3))
    for row, (i, sign) in enumerate(parse_axes(spec)):
        m[row, i] = sign
    return m


def axes_string(m: np.ndarray) -> str:
    parts = []
    for row in m:
        i = int(np.argmax(np.abs(row)))
        parts.append(("-" if row[i] < 0 else "") + AXIS_NAMES[i])
    return ",".join(parts)


def nearest_axis(v: np.ndarray) -> np.ndarray:
    e = np.zeros(3)
    i = int(np.argmax(np.abs(v)))
    e[i] = math.copysign(1.0, v[i])
    return e


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))))))


def read_cmd(bag: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """/cmd_vel（Twist 沒有時間戳，用錄影收到的時間）。"""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from geometry_msgs.msg import Twist
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id="mcap"), rosbag2_py.ConverterOptions("cdr", "cdr"))
    reader.set_filter(rosbag2_py.StorageFilter(topics=["/cmd_vel"]))
    t, v, w = [], [], []
    while reader.has_next():
        _, data, ns = reader.read_next()
        msg = deserialize_message(data, Twist)
        t.append(ns * 1e-9)
        v.append(msg.linear.x)
        w.append(msg.angular.z)
    return np.array(t), np.array(v), np.array(w)


def segments(t_cmd: np.ndarray, mask: np.ndarray, min_s: float) -> list[tuple[float, float]]:
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = t_cmd[i]
        if (not m or i == len(mask) - 1) and start is not None:
            end = t_cmd[i]
            if end - start >= min_s:
                out.append((start, end))
            start = None
    return out


def detect_axes(t, a, w, t_cmd, v_cmd, w_cmd) -> dict:
    """回傳目前車身座標下量到的 上 / 前 / 左轉軸，以及修正矩陣 C（新車身 = C · 目前車身）。"""
    first_cmd = t_cmd[np.flatnonzero((np.abs(v_cmd) > 0.02) | (np.abs(w_cmd) > 0.1))[0]] if len(t_cmd) else t[-1]
    still = (t < first_cmd - 0.3) & (t > t[0] + 0.5)
    if still.sum() < 100:
        raise RuntimeError("錄影開頭沒有足夠的靜止段（第一個遙控指令之前至少 1 s）")
    up = a[still].mean(axis=0)
    bias = w[still].mean(axis=0)
    out = {"up": up, "fwd": None, "turn": None}
    fwd_seg = segments(t_cmd, (v_cmd > 0.05) & (np.abs(w_cmd) < 0.1), 0.3)
    if fwd_seg:
        s0 = fwd_seg[0][0]
        sel = (t >= s0) & (t < s0 + 0.4)       # 起步那一下加速度最大
        f = a[sel].mean(axis=0) - up
        out["fwd"] = f - (f @ up) / (up @ up) * up
        out["fwd_accel_m_s2"] = float(np.linalg.norm(out["fwd"]))
    turn_seg = segments(t_cmd, (w_cmd > 0.3) & (np.abs(v_cmd) < 0.05), 0.5)
    if turn_seg:
        sel = np.zeros(len(t), bool)
        for s0, s1 in turn_seg:
            sel |= (t >= s0 + 0.3) & (t <= s1)
        out["turn"] = w[sel].mean(axis=0) - bias
    e_up = nearest_axis(up)
    if out["fwd"] is not None and np.linalg.norm(out["fwd"]) > 0.1:
        e_fwd = nearest_axis(out["fwd"])
    else:
        e_fwd = None
    out["e_up"], out["e_fwd"] = e_up, e_fwd
    return out


def cmd_axes(args) -> int:
    t, a, w = read_imu(args.bag, args.imu_topic)
    t_cmd, v_cmd, w_cmd = read_cmd(args.bag)
    d = detect_axes(t, a, w, t_cmd, v_cmd, w_cmd)
    car = yaml.safe_load(args.car.read_text(encoding="utf-8"))
    current = car["imu"].get("axes", "x,y,z")
    res = {"current_axes": current, "up_measured": d["up"].round(3).tolist(),
           "tilt_from_nearest_axis_deg": round(angle_deg(d["up"], d["e_up"]), 2)}
    warn = []
    if res["tilt_from_nearest_axis_deg"] > 3:
        warn.append(f"晶片相對車身傾斜 {res['tilt_from_nearest_axis_deg']:.1f}°（> 3°）：墊平，OpenVINS 假設 IMU 和車身同向")
    if d["e_fwd"] is None:
        warn.append("沒有直線前進的起步段（或加速度 < 0.1 m/s²）：只能確認哪個軸朝上")
        res["warnings"] = warn
        res["up_axis_ok"] = bool(d["e_up"][2] == 1)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["up_axis_ok"] else 1
    e_left = np.cross(d["e_up"], d["e_fwd"])
    c = np.vstack([d["e_fwd"], e_left, d["e_up"]])          # 新車身 = C · 目前車身
    new_axes = axes_string(c @ axes_matrix(current))
    res.update({"fwd_measured": d["fwd"].round(3).tolist(), "fwd_accel_m_s2": round(d["fwd_accel_m_s2"], 3),
                "suggested_axes": new_axes, "changed": new_axes.replace(" ", "") != current.replace(" ", "")})
    if d["turn"] is not None:
        turn_new = c @ d["turn"]
        res["left_turn_gyro_in_new_axes"] = turn_new.round(3).tolist()
        if turn_new[2] <= 0 or abs(turn_new[2]) < 2 * np.abs(turn_new[:2]).max():
            warn.append("左轉時新軸向的陀螺儀 z 不是主要的正值：遙控方向或接線可能反了，先別寫入")
    else:
        warn.append("沒有原地左轉段，陀螺儀方向沒有交叉檢查")
    res["warnings"] = warn
    print(json.dumps(res, indent=2, ensure_ascii=False))
    out = args.out or (args.run / "calib_imu_axes.json" if args.run else None)
    if out:
        out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.write and res["changed"]:
        if any("先別寫入" in x for x in warn):
            print("有警告，不寫入", file=sys.stderr)
            return 1
        from hw.car_yaml import update_car_yaml
        update_car_yaml(args.car, {"imu.axes": new_axes})
        print(f"已寫入 {args.car}：imu.axes = {new_axes}；重跑 hw/make_car_manifest.py 並重新錄影（舊錄影已經套用舊軸向）")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("noise", "axes"):
        p = sub.add_parser(name)
        p.add_argument("--run", type=Path)
        p.add_argument("--bag", type=Path)
        p.add_argument("--imu-topic", default="/imu/data")
        p.add_argument("--car", type=Path, default=ROOT / "hw" / "car.yaml")
        p.add_argument("--write", action="store_true", help="把建議值寫回 --car")
        p.add_argument("--out", type=Path)
        if name == "noise":
            p.add_argument("--inflate", type=float, default=3.0)
            p.add_argument("--skip-s", type=float, default=5.0, help="略過開頭幾秒（按下錄影時可能碰到車）")
    args = parser.parse_args()
    if args.bag is None:
        if args.run is None:
            parser.error("要給 --run 或 --bag")
        args.bag = args.run / "bag"
    return cmd_noise(args) if args.cmd == "noise" else cmd_axes(args)


if __name__ == "__main__":
    raise SystemExit(main())
