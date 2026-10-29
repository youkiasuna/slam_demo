"""互動模式：Gazebo 畫面上拖曳的目標標記 → Nav2 導航目標（更新紀錄 051）。

sim/generate_world.py --goal-marker 會放一個紅色圓盤 goal_marker（機器人相機看不到），它的 PosePublisher 發布
/model/goal_marker/pose；run_nav_sim.sh 在 INTERACTIVE=1 時橋接成 /sim/goal_marker（geometry_msgs/PoseStamped，世界座標）。
標記離上一個目標超過 min_move 公尺、而且停住 stable_s 秒，就送出 NavigateToPose（map 座標；模擬中 map 以已知出發點對齊世界座標）。
車子還在走時換目標：取消舊的、送新的。RViz 的「2D Goal Pose」照常可用（Nav2 的 bt_navigator 直接收 /goal_pose）。

標記的位置是 Gazebo 世界座標，只當「使用者要去哪裡」，不進定位。實機沒有 Gazebo，用 RViz 指定目標。
每個目標的結果照 run_goals.py 的格式寫進 --out，結束後 tools/eval_nav.py 可以評估。
"""

from __future__ import annotations

import argparse
import json
import math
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


class MarkerTracker:
    """標記位置 → 要不要送新目標。第一筆當基準（啟動時標記在原位，不送）。"""

    def __init__(self, min_move_m: float = 0.15, stable_s: float = 1.0, still_m: float = 0.02):
        self.min_move, self.stable_s, self.still = min_move_m, stable_s, still_m
        self.target = None       # 上一個送出的目標（或基準）
        self.cand = None         # (x, y, yaw, 開始停住的時間)

    def update(self, t: float, x: float, y: float, yaw: float):
        """回傳要送的 (x, y, yaw) 或 None。"""
        if self.target is None:
            self.target = (x, y)
            return None
        if self.cand is None or math.hypot(x - self.cand[0], y - self.cand[1]) > self.still:
            self.cand = (x, y, yaw, t)
            return None
        if t - self.cand[3] >= self.stable_s and math.hypot(x - self.target[0], y - self.target[1]) > self.min_move:
            self.target = (x, y)
            return x, y, yaw
        return None


class GoalMarker(Node):
    def __init__(self, out: Path, tracker: MarkerTracker, topic: str):
        super().__init__("goal_marker", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.out, self.tracker = out, tracker
        self.client = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.goal_handle = None
        self.current = None      # 目前的目標紀錄（dict）
        self.resend = None       # VIO 恢復期間失敗、恢復後要重送的目標
        self.results = []
        self.guard_state = "ok"
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(String, "/vio_guard/state", self.on_guard, latched)
        self.create_subscription(PoseStamped, topic, self.on_marker, 10)
        self.out.write_text(json.dumps({"results": []}) + "\n", encoding="utf-8")   # 沒送任何目標時評估也讀得到
        self.get_logger().info("互動模式：在 Gazebo 拖曳紅色目標標記（停住 1 秒後出發），或在 RViz 用 2D Goal Pose")

    def now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def on_guard(self, msg: String) -> None:
        self.guard_state = msg.data
        if msg.data == "ok" and self.resend is not None:
            x, y, yaw = self.resend
            self.resend = None
            self.get_logger().info("VIO 已恢復，重送目標")
            self.send(x, y, yaw)

    def on_marker(self, msg: PoseStamped) -> None:
        p, q = msg.pose.position, msg.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        goal = self.tracker.update(self.now_s(), p.x, p.y, yaw)
        if goal is not None:
            self.send(*goal)

    def send(self, x: float, y: float, yaw: float) -> None:
        if self.guard_state != "ok":
            # VIO 恢復中：global costmap 沒有新的障礙點、Nav2 會很快中止（interactive3_s33：1.5 s）。先記著，恢復後出發；
            # 這段時間又拖了標記就用最新的
            self.resend = (x, y, yaw)
            self.get_logger().info(f"VIO 恢復中，恢復後前往 ({x:.2f}, {y:.2f})")
            return
        if not self.client.wait_for_server(timeout_sec=5.0):
            self.get_logger().warn("等不到 navigate_to_pose 動作伺服器，這個目標沒有送出")
            return
        if self.goal_handle is not None:
            self.goal_handle.cancel_goal_async()   # 換目標：取消舊的（結果回呼會記成 canceled）
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = "map"
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x, goal.pose.pose.position.y = float(x), float(y)
        goal.pose.pose.orientation.z, goal.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        record = {"goal": [round(x, 3), round(y, 3)], "start_s": self.now_s(), "source": "gazebo_marker"}
        self.get_logger().info(f"前往 ({x:.2f}, {y:.2f})")
        self.client.send_goal_async(goal).add_done_callback(lambda f: self.on_accepted(f, record, (x, y, yaw)))

    def on_accepted(self, future, record: dict, target) -> None:
        handle = future.result()
        if handle is None or not handle.accepted:
            self.get_logger().warn("目標被 Nav2 拒絕")
            return
        self.goal_handle, self.current = handle, record
        handle.get_result_async().add_done_callback(lambda f: self.on_result(f, handle, record, target))

    def on_result(self, future, handle, record: dict, target) -> None:
        res = future.result()
        record["status"] = STATUS.get(res.status, f"status_{res.status}")
        record["end_s"] = self.now_s()
        if handle is self.goal_handle:
            self.goal_handle = None
        if record["status"] == "aborted" and self.guard_state != "ok":
            self.resend = target   # VIO 恢復期間失敗：恢復後重送（同 run_goals.py）
        self.get_logger().info(f"  → {record['status']}（{record['end_s'] - record['start_s']:.1f} s）")
        self.results.append(record)
        self.out.write_text(json.dumps({"results": self.results}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="目標結果（run_goals.py 的格式）")
    parser.add_argument("--topic", default="/sim/goal_marker", help="目標標記的位姿（PoseStamped）")
    parser.add_argument("--min-move", type=float, default=0.15, help="標記離上一個目標超過這麼多公尺才送新目標")
    parser.add_argument("--stable-s", type=float, default=1.0, help="標記停住這麼久才送出（拖曳途中不送）")
    args = parser.parse_args()
    rclpy.init()
    node = GoalMarker(args.out, MarkerTracker(args.min_move, args.stable_s), args.topic)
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
