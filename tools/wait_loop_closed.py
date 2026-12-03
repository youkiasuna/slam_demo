"""等 relocalizer 的 /reloc/loop_closed（latched），寫成 JSON 檔（更新紀錄 081，run_real.sh 用）。

用法：wait_loop_closed.py <輸出檔> [--timeout 20] [--ignore <要忽略的舊訊息>]
沒等到時寫 {"closed": false}。結束碼都是 0（迴環修正失敗不影響之後的流程）。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out")
    ap.add_argument("--timeout", type=float, default=20.0)
    ap.add_argument("--ignore", default="")
    a = ap.parse_args()
    rclpy.init()
    node = rclpy.create_node("loop_wait")
    got: dict[str, str] = {}
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)

    def on_msg(m: String) -> None:
        if m.data != a.ignore:
            got.setdefault("msg", m.data)

    node.create_subscription(String, "/reloc/loop_closed", on_msg, latched)
    end = time.monotonic() + a.timeout
    while "msg" not in got and time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.2)
    result = json.loads(got["msg"]) if "msg" in got else {"closed": False}
    Path(a.out).write_text(json.dumps(result, indent=2) + "\n")
    brief = {k: result[k] for k in ("shift_xy", "yaw", "traveled", "open", "closed") if k in result}
    print("迴環修正：", json.dumps(brief, ensure_ascii=False) if brief else "沒有結果")
    node.destroy_node()
    rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
