"""實車錄影重播成「現在」的感測器（098）：取代 esp32_bridge 與 phone_bridge，讓 run_real.sh 的其餘流程（VIO、深度、建圖、迴環、
vio_guard、relocalizer、Nav2）不接硬體也能整個跑一次。訊息的 header 時間戳加上同一個位移（現在 − bag 第一筆），按錄影時的
接收時間節奏發布；遙控指令（沒有 header）照時間發到 --cmd-to。車子不會照 Nav2 的指令動，所以只能驗證建圖圈與導航的啟動，
不能驗證導航本身。

用法：python tools/replay_real.py <bag> [--until 360] [--mark-at 305 --mark-file F] [--cmd-from /cmd_vel_safe --cmd-to /cmd_vel_teleop]
  --until：重播到 bag 開始後幾秒為止（例如建圖圈結束時），之後發布 /replay/done 並結束
"""
from __future__ import annotations

import argparse
import time

import rclpy
import rosbag2_py
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from std_msgs.msg import Empty

SENSORS = ["/camera/image_raw", "/camera/camera_info", "/imu/data", "/phone/imu"]


def shift_stamp(msg, delta_ns: int) -> None:
    st = msg.header.stamp
    ns = st.sec * 1_000_000_000 + st.nanosec + delta_ns
    st.sec, st.nanosec = ns // 1_000_000_000, ns % 1_000_000_000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("bag")
    ap.add_argument("--until", type=float, default=float("inf"), help="重播到 bag 開始後幾秒")
    ap.add_argument("--cmd-from", default="/cmd_vel_safe", help="錄影裡的遙控指令 topic（094 前遙控發 /cmd_vel_safe）")
    ap.add_argument("--cmd-to", default="/cmd_vel_teleop")
    ap.add_argument("--mark-at", type=float, default=None, help="播到 bag 開始後幾秒時建立 --mark-file（run_real 當作按 Enter）")
    ap.add_argument("--mark-file", default="")
    a = ap.parse_args()

    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=a.bag, storage_id="mcap"), rosbag2_py.ConverterOptions("cdr", "cdr"))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    topics = [t for t in SENSORS if t in types] + ([a.cmd_from] if a.cmd_from in types else [])
    r.set_filter(rosbag2_py.StorageFilter(topics=topics))

    rclpy.init()
    node = rclpy.create_node("replay_real")
    qos = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)
    pubs = {t: node.create_publisher(get_message(types[t]), a.cmd_to if t == a.cmd_from else t, qos) for t in topics}
    done = node.create_publisher(Empty, "/replay/done", 10)
    counts = {t: 0 for t in topics}
    t0_bag = None
    delta_ns = 0
    t0_wall = 0.0
    last_log = time.monotonic()
    while r.has_next() and rclpy.ok():
        tp, data, ts = r.read_next()
        if t0_bag is None:
            t0_bag = ts
            t0_wall = time.monotonic()
            delta_ns = node.get_clock().now().nanoseconds - ts
            node.get_logger().info(f"重播 {a.bag}：時間戳位移 {delta_ns * 1e-9:.1f} s，到 bag 開始後 {a.until:.0f} s 為止")
        rel = (ts - t0_bag) * 1e-9
        if rel > a.until:
            break
        if a.mark_at is not None and a.mark_file and rel >= a.mark_at:
            open(a.mark_file, "w").close()
            node.get_logger().info(f"{rel:.1f} s：建立 {a.mark_file}")
            a.mark_at = None
        wait = t0_wall + rel - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        msg = deserialize_message(data, get_message(types[tp]))
        if hasattr(msg, "header"):
            shift_stamp(msg, delta_ns)
        pubs[tp].publish(msg)
        counts[tp] += 1
        if time.monotonic() - last_log > 20:
            last_log = time.monotonic()
            node.get_logger().info(f"{rel:.0f} s：" + "、".join(f"{t} {n}" for t, n in counts.items()))
    done.publish(Empty())
    node.get_logger().info("重播結束：" + "、".join(f"{t} {n}" for t, n in counts.items()))
    time.sleep(1.0)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
