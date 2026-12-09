"""等到 TF parent → child 查得到（或逾時）才結束：Nav2 啟動時 local costmap 要 base_link → odom，
查不到就整個 bringup 中止（111：rs5_lap2_r1 啟動與重試都失敗，4 個目標全被拒絕）。
用法：python tools/wait_tf.py [--parent odom] [--child base_link] [--timeout 120]；查到 exit 0，逾時 exit 1。"""
import argparse
import sys
import time

import rclpy
from rclpy.duration import Duration
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--parent", default="odom")
    p.add_argument("--child", default="base_link")
    p.add_argument("--timeout", type=float, default=120.0, help="牆鐘秒數")
    a = p.parse_args()
    rclpy.init()
    node = rclpy.create_node("wait_tf", parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", value=True)])
    buf = Buffer()
    TransformListener(buf, node)
    end = time.monotonic() + a.timeout
    ok = False
    while time.monotonic() < end and not ok:
        rclpy.spin_once(node, timeout_sec=0.2)
        ok = buf.can_transform(a.parent, a.child, Time(), Duration(seconds=0))
    print(f"TF {a.parent} → {a.child}：{'有' if ok else f'{a.timeout:.0f} 秒內查不到'}", flush=True)
    node.destroy_node()
    rclpy.try_shutdown()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
