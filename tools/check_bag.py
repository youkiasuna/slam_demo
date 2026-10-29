"""檢查錄影完整性：每個感測器話題的筆數、頻率、最長間隔（依 header 時間戳）。

筆數少於預期的 min_ratio 或間隔超過 max_gap_s 時判定失敗，避免丟訊息的錄影混進評估。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from bag_utils import bag_topics, read_messages, stamp_s


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--min-ratio", type=float, default=0.98)
    parser.add_argument("--max-gap-s", type=float, default=0.3)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    expected_hz = {"/camera/image_raw": manifest["camera"]["rate_hz"], "/imu/data": manifest["imu"]["rate_hz"],
                   "/sim/truth_odom": 100.0}
    if manifest.get("depth_rate_hz") and "/sim/depth" in bag_topics(args.bag):
        expected_hz["/sim/depth"] = manifest["depth_rate_hz"]
    if manifest.get("stereo"):
        expected_hz[manifest["stereo"]["right_topic"]] = manifest["camera"]["rate_hz"]
    stamps: dict[str, list[float]] = {t: [] for t in expected_hz}
    for topic, msg in read_messages(args.bag, list(expected_hz)):
        stamps[topic].append(stamp_s(msg))

    report, ok = {}, True
    for topic, values in stamps.items():
        t = np.sort(np.array(values))
        if len(t) < 2:
            report[topic] = {"count": len(t), "pass": False}
            ok = False
            continue
        span = t[-1] - t[0]
        expected = span * expected_hz[topic] + 1
        gaps = np.diff(t)
        entry = {"count": int(len(t)), "expected": int(round(expected)), "ratio": float(len(t) / expected),
                 "rate_hz": float((len(t) - 1) / span), "max_gap_s": float(gaps.max()),
                 "duplicates": int((gaps <= 0).sum()), "span_s": float(span)}
        entry["pass"] = entry["ratio"] >= args.min_ratio and entry["max_gap_s"] <= args.max_gap_s
        ok &= entry["pass"]
        report[topic] = entry
    if manifest.get("stereo"):
        # OpenVINS 雙目要左右同一個時間戳才配得成對（更新紀錄 056）
        left = set(stamps["/camera/image_raw"])
        right = set(stamps[manifest["stereo"]["right_topic"]])
        report["stereo_paired_ratio"] = len(left & right) / max(1, len(left))
        ok &= report["stereo_paired_ratio"] >= args.min_ratio
    report["pass"] = ok
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    if not ok:
        print("錄影不完整", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
