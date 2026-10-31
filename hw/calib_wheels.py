"""後輪編碼器的輪徑與等效輪距（更新紀錄 062），從 run_real.sh 的錄影（/wheel/ticks、/imu/data）算。

radius：地上貼兩條膠帶、捲尺量距離（建議 3 m 以上），車子從第一條遙控直線開到第二條、停住。錄影開頭與結尾都要靜止。
  輪半徑 = 量到的距離 / (左右平均圈數 × 2π)。順便報左右脈衝比（輪徑差）與航向變化（> 10° 表示沒開直，距離會偏長）。
track：原地左轉、右轉各 3 圈以上（開頭靜止 2 s 給陀螺儀扣 bias）。等效輪距 = 左右輪走的弧長差 / 陀螺儀量到的轉角。
  4 輪滑移轉向的車原地轉時輪子會側滑，等效輪距比實際輪距大（常見 1.2–2 倍）；控制（esp32_bridge 的 track_width）要用等效的。

  pixi run python hw/calib_wheels.py radius --run outputs/real/<run> --distance 3.00 [--write]
  pixi run python hw/calib_wheels.py track --run outputs/real/<run> [--write]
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


def read_ticks(bag: Path) -> tuple[np.ndarray, np.ndarray]:
    from bag_utils import read_messages, stamp_s
    t, lr = [], []
    for _, msg in read_messages(bag, ["/wheel/ticks"]):
        t.append(stamp_s(msg))
        lr.append(msg.position[:2])
    return np.array(t), np.array(lr, dtype=float)


def yaw_change(t: np.ndarray, wz: np.ndarray, t0: float, t1: float, bias: float) -> float:
    sel = (t >= t0) & (t <= t1)
    return float(np.trapezoid(wz[sel] - bias, t[sel])) if hasattr(np, "trapezoid") else float(np.trapz(wz[sel] - bias, t[sel]))


def motion_span(t: np.ndarray, ticks: np.ndarray, still_counts: float = 2.0) -> tuple[float, float, float]:
    """輪子開始轉到停下的時間，以及開始前靜止了多久（給陀螺儀扣 bias）。"""
    moved = np.abs(ticks - ticks[0]).max(axis=1) > still_counts
    if not moved.any():
        raise RuntimeError("錄影裡輪子沒有轉（/wheel/ticks 沒變）")
    i0 = int(np.argmax(moved))
    total = np.abs(ticks - ticks[-1]).max(axis=1) > still_counts
    i1 = len(t) - 1 - int(np.argmax(total[::-1]))
    return float(t[i0]), float(t[i1]), float(t[i0] - t[0])


def calibrate_radius(t, ticks, t_imu, wz, distance: float, cpr: float) -> dict:
    t0, t1, still = motion_span(t, ticks)
    bias = float(np.mean(wz[t_imu < t0 - 0.2])) if still > 1.0 else 0.0
    d = ticks[-1] - ticks[0]
    revs = float(np.mean(d)) / cpr
    if revs <= 0:
        raise RuntimeError(f"平均脈衝 {np.mean(d):.0f}：車子往後開了，或編碼器方向反了（韌體 ENC_*_INVERT）")
    radius = distance / (2 * math.pi * revs)
    heading = math.degrees(yaw_change(t_imu, wz, t0 - 0.5, t1 + 0.5, bias))
    return {"distance_m": distance, "ticks_left": float(d[0]), "ticks_right": float(d[1]),
            "left_right_ratio": round(float(d[0] / d[1]), 4) if d[1] else None,
            "wheel_radius_m": round(radius, 5), "heading_change_deg": round(heading, 1), "duration_s": round(t1 - t0, 1)}


def calibrate_track(t, ticks, t_imu, wz, radius: float, cpr: float) -> dict:
    t0, t1, still = motion_span(t, ticks)
    if still < 1.0:
        raise RuntimeError("輪子開始轉之前要先靜止 1 s 以上（陀螺儀 bias）")
    bias = float(np.mean(wz[t_imu < t0 - 0.2]))
    arc = (ticks[:, 1] - ticks[:, 0]) * 2 * math.pi * radius / cpr          # 右 − 左的弧長差
    # 分段：弧長差持續增加 = 左轉、持續減少 = 右轉，每段各自算
    out = {"segments": []}
    rate = np.gradient(arc, t)
    sign = np.sign(np.where(np.abs(rate) > 0.02, rate, 0))
    i = 0
    while i < len(t):
        if sign[i] == 0:
            i += 1
            continue
        j = i
        while j + 1 < len(t) and sign[j + 1] == sign[i]:
            j += 1
        if t[j] - t[i] > 2.0:
            dyaw = yaw_change(t_imu, wz, t[i], t[j], bias)
            darc = float(arc[j] - arc[i])
            if abs(dyaw) > math.radians(90):
                out["segments"].append({"direction": "left" if darc > 0 else "right", "yaw_deg": round(math.degrees(dyaw), 1),
                                        "arc_diff_m": round(darc, 3), "track_effective_m": round(darc / dyaw, 4)})
        i = j + 1
    if not out["segments"]:
        raise RuntimeError("找不到 90° 以上的原地轉（每個方向至少轉一圈）")
    tracks = [s["track_effective_m"] for s in out["segments"]]
    out["track_effective_m"] = round(float(np.median(tracks)), 4)
    out["spread_m"] = round(float(np.ptp(tracks)), 4)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("radius", "track"):
        p = sub.add_parser(name)
        p.add_argument("--run", type=Path)
        p.add_argument("--bag", type=Path)
        p.add_argument("--car", type=Path, default=ROOT / "hw" / "car.yaml")
        p.add_argument("--write", action="store_true")
        if name == "radius":
            p.add_argument("--distance", type=float, required=True, help="捲尺量的直線距離（m）")
    args = parser.parse_args()
    bag = args.bag or (args.run / "bag")
    car = yaml.safe_load(args.car.read_text(encoding="utf-8"))
    cpr = float(car["encoder"]["counts_per_rev"])
    from hw.calib_imu import read_imu
    t_imu, _, w = read_imu(bag)
    t, ticks = read_ticks(bag)
    warn = []
    if args.cmd == "radius":
        res = calibrate_radius(t, ticks, t_imu, w[:, 2], args.distance, cpr)
        res["current_wheel_radius_m"] = car["wheel_radius"]
        if abs(res["heading_change_deg"]) > 10:
            warn.append(f"航向變了 {res['heading_change_deg']:.0f}°：沒有開直，實際路徑比捲尺距離長，輪徑會估大")
        if res["left_right_ratio"] and abs(res["left_right_ratio"] - 1) > 0.05:
            warn.append(f"左右脈衝差 {100 * (res['left_right_ratio'] - 1):+.1f}%：輪徑不同或有一邊打滑，檢查輪胎")
        if abs(res["wheel_radius_m"] / car["wheel_radius"] - 1) > 0.15:
            warn.append("和 car.yaml 差超過 15%：先確認 counts_per_rev（馬達規格、4 倍頻）")
        updates = {"wheel_radius": res["wheel_radius_m"]}
    else:
        res = calibrate_track(t, ticks, t_imu, w[:, 2], float(car["wheel_radius"]), cpr)
        res["current_track_width_m"] = car["track_width"]
        if res["spread_m"] > 0.1 * res["track_effective_m"]:
            warn.append(f"各段差 {res['spread_m']:.3f} m（> 10%）：地面摩擦不均或左右馬達不對稱，多轉幾圈")
        updates = {"track_width": res["track_effective_m"]}
    res["warnings"] = warn
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if args.run:
        (args.run / f"calib_wheels_{args.cmd}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.write:
        from hw.car_yaml import update_car_yaml
        update_car_yaml(args.car, updates)
        print(f"已寫入 {args.car}：{updates}（舊檔 .bak）；重跑 hw/make_car_manifest.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
