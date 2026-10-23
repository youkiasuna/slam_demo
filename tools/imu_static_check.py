"""用錄影開頭的靜止段檢查 IMU 噪聲是否和場景設定相符。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from bag_utils import read_messages, stamp_s


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--static-seconds", type=float, default=3.0, help="取開頭幾秒（須在駕駛的靜止段內）")
    parser.add_argument("--tolerance", type=float, default=0.2, help="標準差容許的相對誤差")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))

    gyro, accel, stamps = [], [], []
    for _, msg in read_messages(args.bag, ["/imu/data"]):
        t = stamp_s(msg)
        if stamps and t - stamps[0] > args.static_seconds:
            break
        stamps.append(t)
        w, a = msg.angular_velocity, msg.linear_acceleration
        gyro.append((w.x, w.y, w.z))
        accel.append((a.x, a.y, a.z))
    gyro, accel = np.array(gyro), np.array(accel)
    if len(stamps) < 100:
        print(f"靜止段樣本太少：{len(stamps)}", file=sys.stderr)
        return 1

    expected = {"gyro": manifest["imu"]["gyro_stddev"], "accel": manifest["imu"]["accel_stddev"]}
    measured = {"gyro": gyro.std(axis=0).tolist(), "accel": accel.std(axis=0).tolist()}
    ratio = {k: [m / expected[k] for m in measured[k]] for k in measured}
    ok = all(abs(r - 1) <= args.tolerance for rs in ratio.values() for r in rs)
    report = {
        "samples": len(stamps),
        "rate_hz": round((len(stamps) - 1) / (stamps[-1] - stamps[0]), 2),
        "expected_stddev": expected,
        "measured_stddev": measured,
        "ratio": ratio,
        "gyro_mean_rad_s": gyro.mean(axis=0).tolist(),
        "accel_mean_m_s2": accel.mean(axis=0).tolist(),
        "accel_norm_mean": float(np.linalg.norm(accel.mean(axis=0))),
        "pass": ok,
    }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
