"""訂閱 SLAM 輸出的位姿，寫成 TUM 軌跡檔（時間用訊息 header，也就是影像的模擬時間）。

另外記錄每筆位姿從影像時間到收到的延遲（以 /clock 的模擬時間計）。
"""

from __future__ import annotations

import argparse
import json
import signal
from pathlib import Path

import rclpy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter

from bag_utils import pose_to_tum, stamp_s

TYPES = {"odometry": Odometry, "pose_cov": PoseWithCovarianceStamped, "pose": PoseStamped}


class PoseLogger(Node):
    def __init__(self, topic: str, kind: str, out: Path):
        super().__init__("pose_logger", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.kind = kind
        self.file = out.open("w", encoding="utf-8")
        self.latency = []
        self.count = 0
        self.create_subscription(TYPES[kind], topic, self.on_pose, 50)

    def on_pose(self, msg) -> None:
        pose = msg.pose if self.kind == "pose" else msg.pose.pose
        t = stamp_s(msg)
        self.file.write(pose_to_tum(t, pose) + "\n")
        self.count += 1
        now = self.get_clock().now().nanoseconds * 1e-9
        if now > 0:
            self.latency.append(now - t)

    def close(self) -> dict:
        self.file.close()
        lat = sorted(self.latency)
        pick = (lambda q: lat[min(len(lat) - 1, int(q * len(lat)))]) if lat else (lambda q: None)
        return {"poses": self.count, "latency_sim_s": {"p50": pick(0.5), "p95": pick(0.95), "max": lat[-1] if lat else None}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topic", required=True)
    parser.add_argument("--type", choices=sorted(TYPES), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stats", type=Path, default=None)
    args = parser.parse_args()
    rclpy.init()
    node = PoseLogger(args.topic, args.type, args.out)
    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
    while rclpy.ok() and not stop["flag"]:
        rclpy.spin_once(node, timeout_sec=0.1)
    stats = node.close()
    print(json.dumps(stats, ensure_ascii=False))
    if args.stats:
        args.stats.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    node.destroy_node()
    rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
