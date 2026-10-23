"""對既有錄影注入感測器故障，產生新的 run 目錄，給 scripts/run_openvins.sh 離線評估（階段 5）。

故障種類（可同時使用）：
  --imu-offset-ms   IMU 時間戳整體偏移（相機與 IMU 時鐘不同步）。正值代表 IMU 時間戳比實際晚。
  --imu-jitter-ms   IMU 時間戳抖動（例如在訓練機收到時才打時間戳）。加上常態分布噪聲後保持遞增，
                    模擬封包依序到達、但到達時間不規則。
  --drop-frac       隨機丟掉這個比例的影像。
  --image-delay-ms  影像晚到（時間戳不變，播放時晚這麼久才發布），模擬傳輸延遲。

只複製 SLAM 需要的話題（/clock、影像、IMU）與評估需要的真值；輸出用 zstd_fast 壓縮（不壓縮約 4 GB）。
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message, serialize_message
from rosidl_runtime_py.utilities import get_message

IMU, IMAGE, CLOCK = "/imu/data", "/camera/image_raw", "/clock"


def jittered(stamps_ns: np.ndarray, sigma_ms: float, rng: np.random.Generator) -> np.ndarray:
    """加上常態噪聲後強制嚴格遞增（間隔至少 1 µs），保持原本的先後順序。"""
    noisy = stamps_ns + rng.normal(0.0, sigma_ms * 1e6, len(stamps_ns))
    out = np.empty_like(stamps_ns)
    last = -np.inf
    for i, t in enumerate(noisy):
        last = max(t, last + 1000)
        out[i] = last
    return out.astype(np.int64)


def set_stamp(msg, t_ns: int) -> None:
    msg.header.stamp.sec, msg.header.stamp.nanosec = int(t_ns // 1_000_000_000), int(t_ns % 1_000_000_000)


def stamp_ns(msg) -> int:
    return msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="原始 run 目錄（含 bag/、world.json）")
    parser.add_argument("--out", type=Path, required=True, help="輸出 run 目錄")
    parser.add_argument("--imu-offset-ms", type=float, default=0.0)
    parser.add_argument("--imu-jitter-ms", type=float, default=0.0)
    parser.add_argument("--drop-frac", type=float, default=0.0)
    parser.add_argument("--image-delay-ms", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True)
    shutil.copy(args.run / "world.json", args.out / "world.json")
    truth = args.run / "truth.tum"
    if not truth.exists():
        subprocess.run([sys.executable, str(Path(__file__).with_name("export_truth.py")), "--bag", str(args.run / "bag"),
                        "--out", str(truth)], check=True)
    shutil.copy(truth, args.out / "truth.tum")

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(args.run / "bag"), storage_id="mcap"),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    topics = {t.name: t for t in reader.get_all_topics_and_types() if t.name in (IMU, IMAGE, CLOCK)}
    reader.set_filter(rosbag2_py.StorageFilter(topics=list(topics)))
    records = []
    while reader.has_next():
        records.append(reader.read_next())
    del reader

    rng = np.random.default_rng(args.seed)
    imu_idx = [i for i, (topic, _, _) in enumerate(records) if topic == IMU]
    imu_cls, img_cls = get_message(topics[IMU].type), get_message(topics[IMAGE].type)
    imu_msgs = [deserialize_message(records[i][1], imu_cls) for i in imu_idx]
    imu_stamps = np.array([stamp_ns(m) for m in imu_msgs], dtype=np.int64)
    new_stamps = imu_stamps + int(round(args.imu_offset_ms * 1e6))
    if args.imu_jitter_ms > 0:
        new_stamps = jittered(new_stamps, args.imu_jitter_ms, rng)
    out = []
    for k, i in enumerate(imu_idx):
        if new_stamps[k] <= 0:   # 模擬時間從 0 開始：開頭幾筆加上抖動或負偏移後會變負數，ROS 時間不接受
            continue
        set_stamp(imu_msgs[k], int(new_stamps[k]))
        # 錄影時間跟著時間戳走，播放順序才會和新的時間戳一致
        out.append((IMU, serialize_message(imu_msgs[k]), int(records[i][2] + new_stamps[k] - imu_stamps[k])))
    dropped = images = 0
    delay_ns = int(round(args.image_delay_ms * 1e6))
    for topic, data, t in records:
        if topic == CLOCK:
            out.append((topic, data, t))
        elif topic == IMAGE:
            images += 1
            if rng.random() < args.drop_frac:
                dropped += 1
                continue
            out.append((topic, data, t + delay_ns))
    out.sort(key=lambda r: r[2])

    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=str(args.out / "bag"), storage_id="mcap",
                                          storage_preset_profile="zstd_fast"),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    for meta in topics.values():
        writer.create_topic(meta)
    for topic, data, t in out:
        writer.write(topic, data, t)
    del writer

    summary = {"source": str(args.run), "imu_offset_ms": args.imu_offset_ms, "imu_jitter_ms": args.imu_jitter_ms,
               "drop_frac": args.drop_frac, "image_delay_ms": args.image_delay_ms, "seed": args.seed,
               "imu_messages": len(imu_msgs), "images": images, "images_dropped": dropped,
               "imu_stamp_shift_ms": {"mean": float(np.mean(new_stamps - imu_stamps) / 1e6),
                                      "std": float(np.std(new_stamps - imu_stamps) / 1e6)}}
    (args.out / "fault.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
