#!/usr/bin/env python3
"""流程階段（更新紀錄 101）：run_real.sh 把目前階段寫進 --phase-file（一行，例如 mapping），這裡發布成 /app/phase
（String，transient local，晚連上的網頁也收得到）；網頁按鈕送來的 /app/command 逐行附加到 --command-file，run_real 讀它
（例如 finish_lap 等同建圖圈結束按 Enter）。
  python tools/app_phase.py --phase-file <run>/phase --command-file <run>/app_command
"""
from __future__ import annotations

import argparse
from pathlib import Path


def read_phase(path: Path) -> str | None:
    try:
        text = path.read_text().strip()
    except FileNotFoundError:
        return None
    return text or None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase-file", type=Path, required=True)
    ap.add_argument("--command-file", type=Path, required=True)
    args = ap.parse_args()

    import rclpy
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from std_msgs.msg import String
    rclpy.init()
    node = rclpy.create_node("app_phase")
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
    pub = node.create_publisher(String, "/app/phase", latched)
    last = [None]

    def tick() -> None:
        phase = read_phase(args.phase_file)
        if phase is not None and phase != last[0]:
            pub.publish(String(data=phase))
            node.get_logger().info(f"流程階段：{phase}")
            last[0] = phase

    def on_command(msg: String) -> None:
        with args.command_file.open("a") as f:
            f.write(msg.data.strip() + "\n")
        node.get_logger().info(f"收到流程指令：{msg.data}")

    node.create_subscription(String, "/app/command", on_command, 10)
    node.create_timer(0.5, tick)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
