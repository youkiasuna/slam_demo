"""從錄影匯出彩色影格（PNG，檔名為 ns 時間戳），給單目深度模型離線預測用。

預設只取和 /sim/depth 同一時間點的影格，方便與真值深度比較；沒有深度話題時改用 --every-sec 取樣。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from bag_utils import bag_topics, read_messages


def to_ns(msg) -> int:
    return msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--every-sec", type=float, default=0.2, help="沒有深度話題時的取樣間隔")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    targets = None
    if "/sim/depth" in bag_topics(args.bag):
        targets = {to_ns(m) for _, m in read_messages(args.bag, ["/sim/depth"])}
    written, last = 0, -np.inf
    for _, msg in read_messages(args.bag, ["/camera/image_raw"]):
        t = to_ns(msg)
        if targets is not None:
            if t not in targets:
                continue
        elif t * 1e-9 - last < args.every_sec:
            continue
        last = t * 1e-9
        img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, : msg.width * 3]
        img = img.reshape(msg.height, msg.width, 3)
        if msg.encoding == "rgb8":
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(args.out / f"{t}.png"), img)
        written += 1
    print(f"匯出 {written} 張影格 → {args.out}" + (f"（對應 {len(targets)} 張真值深度）" if targets else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
