"""等待並檢查感測器話題：用 header 時間戳算頻率（不受 Gazebo 即時率影響）。"""

from __future__ import annotations

import argparse
import json
import sys
import time

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, Imu

TOPICS = {
    "/camera/image_raw": Image,
    "/camera/camera_info": CameraInfo,
    "/imu/data": Imu,
    "/sim/truth_odom": Odometry,
}


def stamp_s(msg) -> float:
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


class TopicProbe(Node):
    def __init__(self, topics):
        super().__init__("topic_probe")
        self.stamps = {name: [] for name in topics}
        self.image_ok = None
        for name, kind in topics.items():
            self.create_subscription(kind, name, lambda msg, n=name: self.on_msg(n, msg), qos_profile_sensor_data)

    def on_msg(self, name, msg) -> None:
        self.stamps[name].append(stamp_s(msg))
        if name == "/camera/image_raw" and self.image_ok is None:
            data = bytes(msg.data[:: max(1, len(msg.data) // 4096)])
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
    args = parser.parse_args()

    rclpy.init()
    node = TopicProbe(TOPICS)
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
    if not ok:
        print("頻率不足或影像沒有內容", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
