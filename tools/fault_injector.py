"""對既有錄影注入感測器故障，產生新的 run 目錄，給 scripts/run_openvins.sh 離線評估（階段 5）。

故障種類（可同時使用）：
  --imu-offset-ms   IMU 時間戳整體偏移（相機與 IMU 時鐘不同步）。正值代表 IMU 時間戳比實際晚。
  --imu-jitter-ms   IMU 時間戳抖動。加上常態分布噪聲後保持遞增，相鄰兩筆至少隔名目間隔的 10%
                    （實際感測器的時間戳不會兩筆幾乎疊在一起）。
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


def jittered(stamps_ns: np.ndarray, sigma_ms: float, rng: np.random.Generator, min_gap_frac: float = 0.1) -> np.ndarray:
    """加上常態噪聲後強制遞增，相鄰間隔至少為名目間隔（中位數）的 min_gap_frac，保持原本的先後順序。"""
    min_gap = min_gap_frac * float(np.median(np.diff(stamps_ns)))
    noisy = stamps_ns + rng.normal(0.0, sigma_ms * 1e6, len(stamps_ns))
    out = np.empty_like(stamps_ns)
    last = -np.inf
    for i, t in enumerate(noisy):
        last = max(t, last + min_gap)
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
    last_rec = -1
    for k, i in enumerate(imu_idx):
        if new_stamps[k] <= 0:   # 模擬時間從 0 開始：開頭幾筆加上抖動或負偏移後會變負數，ROS 時間不接受
            continue
        set_stamp(imu_msgs[k], int(new_stamps[k]))
        # 錄影時間跟著時間戳走，且強制與時間戳同順序：原本錄影時間與時間戳的差不固定，
        # 只加位移量會讓播放順序與時間戳順序不同，OpenVINS 收到倒退的 IMU 會發散而結束
        rec = max(int(records[i][2] + new_stamps[k] - imu_stamps[k]), last_rec + 1)
        last_rec = rec
        out.append((IMU, serialize_message(imu_msgs[k]), rec))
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
