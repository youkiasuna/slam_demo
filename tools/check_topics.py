"""等待並檢查感測器話題：用 header 時間戳算頻率（不受 Gazebo 即時率影響）。"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CameraInfo, Image, Imu

TOPICS = {
    "/camera/image_raw": Image,
    "/camera/camera_info": CameraInfo,
    "/imu/data": Imu,
    "/sim/truth_odom": Odometry,
}


def stamp_s(msg) -> float:
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def raw_stamp_s(raw: bytes) -> float:
    """序列化訊息開頭的 header.stamp：4 位元組 CDR 封裝標頭後是 int32 sec、uint32 nanosec。"""
    sec, nanosec = struct.unpack_from("<iI", raw, 4)
    return sec + nanosec * 1e-9


class TopicProbe(Node):
    def __init__(self, topics):
        super().__init__("topic_probe")
        self.stamps = {name: [] for name in topics}
        self.image_ok = None
        for name, kind in topics.items():
            # 影像用 reliable、不反序列化只讀時間戳：雙目時兩路 640×480 影像用 best effort 訂閱，左相機會掉約 25%
            # （Gazebo 端完整、reliable 不掉，更新紀錄 056）
            raw = kind is Image
            # IMU 200 Hz 用 sensor_data 的佇列（深度 5）在主機忙時會掉，頻率被低估（實車試跑 149 Hz、橋接本身 200 Hz，更新紀錄 060）
            qos = (QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE) if raw
                   else QoSProfile(depth=400, reliability=ReliabilityPolicy.BEST_EFFORT))
            self.create_subscription(kind, name, lambda msg, n=name, r=raw: self.on_msg(n, msg, r), qos, raw=raw)

    def on_msg(self, name, msg, raw: bool) -> None:
        self.stamps[name].append(raw_stamp_s(msg) if raw else stamp_s(msg))
        # 前 30 張裡有一張有內容就算有（2026-12-02：手機相機剛開始的第一張是全黑，只看第一張時整個 run_real 失敗）
        if name == "/camera/image_raw" and not self.image_ok and len(self.stamps[name]) <= 30:
            image = deserialize_message(msg, Image)
            data = bytes(image.data[:: max(1, len(image.data) // 4096)])
            self.image_ok = len(set(data)) > 8

    def rates(self) -> dict:
        out = {}
        for name, stamps in self.stamps.items():
            span = stamps[-1] - stamps[0] if len(stamps) > 1 else 0.0
            out[name] = {"count": len(stamps), "rate_hz": round((len(stamps) - 1) / span, 2) if span > 0 else 0.0}
        return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, default=60.0, help="等待第一筆訊息的上限（秒）")
    parser.add_argument("--window", type=float, default=5.0, help="收到後量測頻率的時間（秒）")
    parser.add_argument("--min-camera-hz", type=float, default=15.0)
    parser.add_argument("--min-imu-hz", type=float, default=150.0)
    parser.add_argument("--stereo", action="store_true", help="也等右相機 /camera_right/image_raw（更新紀錄 056）")
    parser.add_argument("--real", action="store_true", help="實車：不等 Gazebo 真值 /sim/truth_odom（更新紀錄 060）")
    parser.add_argument("--wheel", action="store_true", help="也等輪速編碼器 /wheel/odom（更新紀錄 060）")
    args = parser.parse_args()

    topics = {**TOPICS, "/camera_right/image_raw": Image} if args.stereo else dict(TOPICS)
    if args.real:
        topics.pop("/sim/truth_odom")
    if args.wheel:
        topics["/wheel/odom"] = Odometry
    rclpy.init()
    node = TopicProbe(topics)
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline and not all(node.stamps.values()):
        rclpy.spin_once(node, timeout_sec=0.1)
    missing = [n for n, s in node.stamps.items() if not s]
    if missing:
        print(f"逾時，沒有收到：{missing}", file=sys.stderr)
        return 1
    for name in node.stamps:
        node.stamps[name].clear()
    end = time.monotonic() + args.window
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    rates = node.rates()
    print(json.dumps({"rates": rates, "image_has_content": node.image_ok}, ensure_ascii=False))
    node.destroy_node()
    rclpy.shutdown()
    ok = (rates["/camera/image_raw"]["rate_hz"] >= args.min_camera_hz
          and rates["/imu/data"]["rate_hz"] >= args.min_imu_hz and node.image_ok)
    if args.stereo:
        ok &= rates["/camera_right/image_raw"]["rate_hz"] >= args.min_camera_hz
    if not ok:
        print("頻率不足或影像沒有內容", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
