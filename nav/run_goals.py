"""依序送出 Nav2 導航目標並記錄結果。不讀 Gazebo 真值；準確度由 tools/eval_nav.py 另外評估。

目標檔（JSON）：{"goals": [[x, y], ...]}，座標為 map frame（與 Gazebo 世界座標相同，因為 map 以已知出發點對齊）。
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

STATUS = {GoalStatus.STATUS_SUCCEEDED: "succeeded", GoalStatus.STATUS_ABORTED: "aborted",
          GoalStatus.STATUS_CANCELED: "canceled"}


class GoalRunner(Node):
    def __init__(self, sim_time: bool = True):
        # sim_time=False：實車（沒有 /clock，用系統時間；nav/explore.py --wall-time，更新紀錄 102）
        super().__init__("goal_runner", parameter_overrides=[Parameter("use_sim_time", value=sim_time)])
        self.client = ActionClient(self, NavigateToPose, "navigate_to_pose")
        # vio_guard 的狀態：恢復期間不送新目標；目標若在恢復期間失敗，恢復後重送
        self.guard_state = "ok"
        self.recovered_during_goal = False
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(String, "/vio_guard/state", self.on_guard, latched)

    def on_guard(self, msg: String) -> None:
        if msg.data != "ok":
            self.recovered_during_goal = True
        self.guard_state = msg.data

    def wait_until_healthy(self, timeout_s: float = 120.0) -> bool:
        deadline = time.monotonic() + timeout_s
        while self.guard_state != "ok" and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.2)
        return self.guard_state == "ok"

    def now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def go(self, x: float, y: float, timeout_s: float) -> dict:
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = "map"
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x, goal.pose.pose.position.y = float(x), float(y)
        goal.pose.pose.orientation.w = 1.0
        start = self.now_s()
        send = self.client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send, timeout_sec=10.0)
        handle = send.result()
        if handle is None or not handle.accepted:
            return {"goal": [x, y], "status": "rejected", "start_s": start, "end_s": self.now_s()}
        result = handle.get_result_async()
        wall_deadline = time.monotonic() + timeout_s * 3   # 模擬比即時慢時仍有上限
        while rclpy.ok() and not result.done():
            rclpy.spin_once(self, timeout_sec=0.1)
            if self.now_s() - start > timeout_s or time.monotonic() > wall_deadline:
                cancel = handle.cancel_goal_async()
                rclpy.spin_until_future_complete(self, cancel, timeout_sec=5.0)
                return {"goal": [x, y], "status": "timeout", "start_s": start, "end_s": self.now_s()}
        status = result.result().status
        return {"goal": [x, y], "status": STATUS.get(status, f"status_{status}"),
                "error_code": int(getattr(result.result().result, "error_code", 0)),
                "start_s": start, "end_s": self.now_s()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--goals", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=120.0, help="每個目標的模擬時間上限（秒）")
    args = parser.parse_args()
    goals = json.loads(args.goals.read_text(encoding="utf-8"))["goals"]
    rclpy.init()
    node = GoalRunner()
    if not node.client.wait_for_server(timeout_sec=60.0):
        print("等不到 navigate_to_pose 動作伺服器")
        # 仍寫出紀錄，評估時這幾個目標都算失敗
        results = [{"goal": [x, y], "status": "no_server", "start_s": 0.0, "end_s": 0.0} for x, y in goals]
        args.out.write_text(json.dumps({"results": results}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return 2
    # 用模擬時間計時：還沒收到 /clock 時 now() 是 0，第一個目標會被誤判為逾時
    deadline = time.monotonic() + 30.0
    while node.now_s() <= 0.0 and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
    results = []
    for x, y in goals:
        node.get_logger().info(f"前往 ({x:.2f}, {y:.2f})")
        recoveries = quick = retried = 0
        for attempt in range(8):
            node.wait_until_healthy()
            node.recovered_during_goal = False
            r = node.go(x, y, args.timeout)
            if r["status"] == "rejected":   # Nav2 剛啟動時可能還沒進入 active
                node.get_logger().warn("目標被拒絕，5 秒後重試")
                time.sleep(5.0)
                continue
            if r["status"] != "succeeded":
                # guard 的狀態可能比 Nav2 的 abort 晚到，稍等再判斷
                end = time.monotonic() + 2.0
                while time.monotonic() < end:
                    rclpy.spin_once(node, timeout_sec=0.1)
            if r["status"] != "succeeded" and node.recovered_during_goal and recoveries < 2:
                recoveries += 1
                node.get_logger().warn("目標在 VIO 恢復期間失敗，等恢復後重送")
                continue
            # 幾秒內就失敗通常是 Nav2 還沒準備好（demo_interior10 第一個目標：2.2 s「Costmap timed out waiting for update」）
            if r["status"] == "aborted" and r["end_s"] - r["start_s"] < 5.0 and quick < 2:
                quick += 1
                node.get_logger().warn("目標很快就失敗，3 秒後重送")
                time.sleep(3.0)
                continue
            # 其他中止重送一次：Nav2 常因暫時的原因中止（b2_gt3：「Failed to transform end pose」TF 太舊，11.7 s 就放棄）
            if r["status"] == "aborted" and not retried:
                retried = 1
                node.get_logger().warn("目標中止，重送一次")
                continue
            break
        r["vio_recoveries"] = recoveries
        node.get_logger().info(f"  → {r['status']}（{r['end_s'] - r['start_s']:.1f} s）")
        results.append(r)
        args.out.write_text(json.dumps({"results": results}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    node.destroy_node()
    rclpy.try_shutdown()
    ok = sum(r["status"] == "succeeded" for r in results)
    print(json.dumps({"succeeded": ok, "total": len(results)}, ensure_ascii=False))
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
