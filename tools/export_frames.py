"""從錄影匯出彩色影格（PNG，檔名為 ns 時間戳），給單目深度模型離線預測用。

預設只取和 /sim/depth 同一時間點的影格，方便與真值深度比較；沒有深度話題時改用 --every-sec 取樣。
--drive-only（實車錄影，depth/distill/prepare.sh 會給）：只取 /cmd_vel 有非零指令前後 --drive-margin-s 內的影格，
靜止等待的畫面幾乎一樣，放進訓練只會讓同一個畫面的比重變大（2026-11-05 實車第一段 12 分鐘裡只有 87 秒在開）。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from bag_utils import bag_topics, read_messages, read_timed


def to_ns(msg) -> int:
    return msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec


def driving_mask(frame_ns: np.ndarray, cmd_ns: np.ndarray, margin_s: float) -> np.ndarray:
    """每張影格前後 margin_s 內有沒有非零指令（cmd_ns：非零 /cmd_vel 的時間）。"""
    cmd_ns = np.sort(np.asarray(cmd_ns, np.int64))
    if len(cmd_ns) == 0:
        return np.zeros(len(frame_ns), bool)
    i = np.clip(np.searchsorted(cmd_ns, frame_ns), 1, len(cmd_ns))
    nearest = np.minimum(np.abs(frame_ns - cmd_ns[i - 1]), np.abs(cmd_ns[np.minimum(i, len(cmd_ns) - 1)] - frame_ns))
    return nearest <= margin_s * 1e9


def nonzero_cmd_times(bag: Path) -> np.ndarray:
    return np.array([t for _, t, m in read_timed(bag, ["/cmd_vel"])
                     if abs(m.linear.x) > 1e-3 or abs(m.angular.z) > 1e-3], np.int64)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--every-sec", type=float, default=0.2, help="沒有深度話題時的取樣間隔")
    parser.add_argument("--drive-only", action="store_true", help="只取 /cmd_vel 有非零指令前後的影格（實車錄影）")
    parser.add_argument("--drive-margin-s", type=float, default=3.0)
    args = parser.parse_args()
    cmd_ns = nonzero_cmd_times(args.bag) if args.drive_only else None
    if cmd_ns is not None and len(cmd_ns) == 0:
        raise SystemExit("--drive-only：錄影裡沒有非零的 /cmd_vel")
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
        if cmd_ns is not None and not driving_mask(np.array([t]), cmd_ns, args.drive_margin_s)[0]:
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
