"""互動模式：使用者拉的目標箭頭 → Nav2 導航目標（位置 + 朝向；更新紀錄 051、053）。

目標來源都發布到 /sim/goal_arrow（geometry_msgs/PoseStamped，map 座標；模擬中 map 以已知出發點對齊世界座標）：
- Gazebo 畫面的「目標箭頭」外掛（sim/gui_plugins/goal_arrow）：在地面上按住左鍵、往車頭方向拖、放開；
  run_nav_sim.sh 把它的 gz.msgs.Pose 橋接過來。
- RViz 的「2D Goal Pose」：互動模式下 view_sim.sh 把它的話題從 /goal_pose 改成 /sim/goal_arrow，才會經過這裡
  （VIO 恢復中先記著、恢復後重送）。

箭頭只取 yaw（roll / pitch 一律丟掉），所以目標一定和地面平行；互動模式的 yaw_goal_tolerance 收緊，車子到點後轉到箭頭方向。
車子還在走時換目標：新目標取代舊的，舊的記成 replaced（不算失敗）。每個目標也把 Gazebo 的 goal_marker 移過去，畫面上看得到目前的目標。

目標只當「使用者要去哪裡」，不進定位。實機沒有 Gazebo，用 RViz 指定目標。
目標檢查（更新紀錄 061，使用者實測的待修第 4 項）：箭頭落在 global costmap 的障礙或膨脹核心（≥ 99）時，
移到 0.6 m 內最近、成本 < 90 的格子（朝向不變），附近沒有就不送並說明；VIO 正常時規劃中止重送一次。
每個目標的結果照 run_goals.py 的格式寫進 --out（另加 goal_yaw），結束後 tools/eval_nav.py 可以評估。
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

STATUS = {GoalStatus.STATUS_SUCCEEDED: "succeeded", GoalStatus.STATUS_ABORTED: "aborted",
          GoalStatus.STATUS_CANCELED: "canceled"}


BLOCKED = 99        # OccupancyGrid：膨脹核心 99、障礙 100（未知 −1 不算，ALLOW_UNKNOWN 時可以規劃穿過）
FREE_ENOUGH = 90    # 移過去的目標要離膨脹核心有一點距離
SNAP_RADIUS_M = 0.6


def snap_goal(grid: np.ndarray, origin_xy: tuple[float, float], res: float, x: float, y: float,
              max_r: float = SNAP_RADIUS_M) -> tuple[float, float, float] | None:
    """目標 (x, y) 在 costmap（H×W，列 = y）上可停就原樣回傳 (x, y, 0)（未知、地圖外也算可以）；
    被擋就回傳 max_r 內最近的已知可通行格子中心與移動距離；沒有就 None。"""
    h, w = grid.shape
    col, row = int((x - origin_xy[0]) / res), int((y - origin_xy[1]) / res)
    if not (0 <= row < h and 0 <= col < w) or grid[row, col] < BLOCKED:
        return x, y, 0.0
    r = int(np.ceil(max_r / res))
    r0, r1, c0, c1 = max(0, row - r), min(h, row + r + 1), max(0, col - r), min(w, col + r + 1)
    sub = grid[r0:r1, c0:c1]
    rows, cols = np.nonzero((sub >= 0) & (sub < FREE_ENOUGH))     # 只移到已知可通行的格子（未知格可能藏著障礙物）
    if len(rows) == 0:
        return None
    cx = origin_xy[0] + (cols + c0 + 0.5) * res
    cy = origin_xy[1] + (rows + r0 + 0.5) * res
    d = np.hypot(cx - x, cy - y)
    i = int(np.argmin(d))
    return (float(cx[i]), float(cy[i]), float(d[i])) if d[i] <= max_r else None


def yaw_of(q) -> float:
    """四元數 → yaw（繞 z 軸），roll / pitch 不管。"""
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class GoalMarker(Node):
    def __init__(self, out: Path, topic: str, world: str | None = None, sim_time: bool = True):
        super().__init__("goal_marker", parameter_overrides=[Parameter("use_sim_time", value=sim_time)])
        self.out, self.world = out, world
        self.client = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.goal_handle = None
        self.current = None      # 目前的目標紀錄（dict）
        self.resend = None       # VIO 恢復期間失敗、恢復後要重送的目標
        self.drops = 0           # 使用者取消過幾次（159）：之前排定的重送作廢
        self.create_subscription(String, "/app/command", self.on_command, 10)
        self.results = []
        self.guard_state = "ok"
        self.gz_procs = []
        self.costmap = None      # (grid, origin_xy, res)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(String, "/vio_guard/state", self.on_guard, latched)
        self.create_subscription(PoseStamped, topic, self.on_arrow, 10)
        self.create_subscription(OccupancyGrid, "/global_costmap/costmap", self.on_costmap, latched)
        self.out.write_text(json.dumps({"results": []}) + "\n", encoding="utf-8")   # 沒送任何目標時評估也讀得到
        self.get_logger().info("互動模式：在 Gazebo 地面上按住左鍵往車頭方向拖、放開（或用 RViz 的 2D Goal Pose）指定目標位置與朝向")

    def now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def on_guard(self, msg: String) -> None:
        self.guard_state = msg.data
        if msg.data == "ok" and self.resend is not None:
            x, y, yaw = self.resend
            self.resend = None
            self.get_logger().info("VIO 已恢復，重送目標")
            self.send(x, y, yaw)

    def on_command(self, msg: String) -> None:
        """網頁按停車、推搖桿或按自動認位置：記著要重送的目標丟掉，車子不會之後自己開走。"""
        if msg.data == "drop_goal":
            self.drops += 1
            if self.resend is not None:
                self.resend = None
                self.get_logger().info("已取消記著的目標")

    def on_costmap(self, msg: OccupancyGrid) -> None:
        grid = np.asarray(msg.data, np.int8).reshape(msg.info.height, msg.info.width)
        self.costmap = (grid, (msg.info.origin.position.x, msg.info.origin.position.y), msg.info.resolution)

    def on_arrow(self, msg: PoseStamped) -> None:
        p = msg.pose.position
        x, y, yaw = p.x, p.y, yaw_of(msg.pose.orientation)
        if self.costmap is not None:
            snapped = snap_goal(self.costmap[0], self.costmap[1], self.costmap[2], x, y)
            if snapped is None:
                self.get_logger().warn(f"目標 ({x:.2f}, {y:.2f}) 在障礙物裡，{SNAP_RADIUS_M} m 內沒有可停的位置，沒有送出；換個地方拉箭頭")
                return
            if snapped[2] > 0:
                self.get_logger().info(f"目標 ({x:.2f}, {y:.2f}) 太靠近障礙物，移到 ({snapped[0]:.2f}, {snapped[1]:.2f})（{snapped[2]:.2f} m）")
                x, y = snapped[0], snapped[1]
        self.show_marker(x, y, yaw)
        self.send(x, y, yaw)

    def show_marker(self, x: float, y: float, yaw: float) -> None:
        """把 Gazebo 的 goal_marker 移到目標（RViz 指定的目標也看得到）；不等結果。"""
        if not self.world:
            return
        self.gz_procs = [p for p in self.gz_procs if p.poll() is None]
        req = (f'name: "goal_marker", position: {{x: {x:.4f}, y: {y:.4f}, z: 0.004}}, '
               f'orientation: {{z: {math.sin(yaw / 2):.6f}, w: {math.cos(yaw / 2):.6f}}}')
        try:
            self.gz_procs.append(subprocess.Popen(
                ["gz", "service", "-s", f"/world/{self.world}/set_pose", "--reqtype", "gz.msgs.Pose",
                 "--reptype", "gz.msgs.Boolean", "--timeout", "2000", "--req", req],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        except OSError as exc:
            self.get_logger().warn(f"移動 Gazebo 目標標記失敗：{exc}")

    def send(self, x: float, y: float, yaw: float, retry: bool = False) -> None:
        if self.guard_state != "ok":
            # VIO 恢復中：global costmap 沒有新的障礙點、Nav2 會很快中止（interactive3_s33：1.5 s）。先記著，恢復後出發；
            # 這段時間又拉了箭頭就用最新的
            self.resend = (x, y, yaw)
            self.get_logger().info(f"VIO 恢復中，恢復後前往 ({x:.2f}, {y:.2f})、朝向 {math.degrees(yaw):.0f}°")
            return
        if not self.client.wait_for_server(timeout_sec=5.0):
            self.get_logger().warn("等不到 navigate_to_pose 動作伺服器，這個目標沒有送出")
            return
        if self.goal_handle is not None:
            # 換目標：bt_navigator 收到新目標就取代舊的（舊的結果是 aborted），記成 replaced、不算失敗。
            # 不能再對舊目標送取消：取消請求到的時候新目標已經是目前的目標，bt_navigator 會把新目標取消掉
            # （arrow_user：換目標後新目標 0.0 s 就 aborted，nav2.log「Client requested to cancel the goal」）
            self.current["replaced"] = True
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = "map"
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x, goal.pose.pose.position.y = float(x), float(y)
        goal.pose.pose.orientation.z, goal.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        record = {"goal": [round(x, 3), round(y, 3)], "goal_yaw": round(yaw, 4), "start_s": self.now_s(),
                  "source": "goal_arrow", "retry": retry}
        self.get_logger().info(f"前往 ({x:.2f}, {y:.2f})、朝向 {math.degrees(yaw):.0f}°")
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
        status = STATUS.get(res.status, f"status_{res.status}")
        record["status"] = "replaced" if record.get("replaced") and status != "succeeded" else status
        record["end_s"] = self.now_s()
        if handle is self.goal_handle:
            self.goal_handle = None
        if record["status"] == "aborted" and self.guard_state != "ok":
            self.resend = target   # VIO 恢復期間失敗：恢復後重送（同 run_goals.py）
        elif record["status"] == "aborted" and not record["retry"] and self.goal_handle is None:
            # VIO 正常時的中止常是暫時的（costmap 還沒更新、TF 太舊，同 run_goals.py）：2 秒後重送一次
            self.get_logger().warn("目標中止，2 秒後重送一次")
            timer = None
            drops = self.drops

            def again():
                timer.cancel()
                if self.goal_handle is None and self.resend is None and self.drops == drops:
                    self.send(*target, retry=True)
            timer = self.create_timer(2.0, again)
        text = "被新目標取代" if record["status"] == "replaced" else record["status"]
        self.get_logger().info(f"  → {text}（{record['end_s'] - record['start_s']:.1f} s）")
        self.results.append(record)
        self.out.write_text(json.dumps({"results": self.results}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="目標結果（run_goals.py 的格式）")
    parser.add_argument("--topic", default="/sim/goal_arrow", help="目標箭頭（PoseStamped，map 座標）")
    parser.add_argument("--world", default=None, help="Gazebo 世界名稱：給了就把 goal_marker 移到每個目標")
    parser.add_argument("--wall-time", action="store_true", help="實車：用系統時間（不用 /clock，更新紀錄 060）")
    args = parser.parse_args()
    rclpy.init()
    node = GoalMarker(args.out, args.topic, args.world, sim_time=not args.wall_time)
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
