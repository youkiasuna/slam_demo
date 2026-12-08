"""不經過 VIO 監測、直接把 /cmd_vel_safe 轉給 /cmd_vel，並依指令送 OpenVINS 的原地轉 / 靜止提示（實車 run_real.sh 的 GUARD=0，更新紀錄 072）。

給實車用：vio_guard 的速度比對在實車上會誤判（馬達 duty 下限讓低速指令實際開得比指令快、單目 VIO 尺度偏大），
判定失效後會自己停車、原地轉掃描，人遙控時看起來像車子自己在開。這裡：
  - 不做任何 VIO 失效偵測與恢復（不重啟 OpenVINS、不停車、不掃描），VIO 發散時要靠人看
  - 指令原樣轉發；上游停止發布時這裡也不發布，esp32_bridge 超過 cmd_timeout_s 沒收到就送 0
  - 提示（patches/open_vins_rotation_hint.patch，每則有效 0.3 s，這裡 20 Hz 重送）：
      原地轉：|v| < rot_v_max 且 |w| ≥ rot_w_min。馬達 duty 下限讓小的線速度也變成原地轉
              （2026-11-20 lap1120_ip11：指令 v 0.01–0.06、w −0.2，陀螺儀 −0.6 rad/s），
              vio_guard 的條件（|v| ≤ 1e-3 持續 0.5 s）在實車遙控時幾乎不會成立
      靜止：車子動過之後指令歸零滿 still_after_s 秒
    同一段錄影離線重播：沒有提示 71 s 路程 205 m（發散）、只送原地轉 4.6 m、兩種都送 2.6 m

  pixi run python nav/cmd_passthrough.py [--ros-args -p hints:=false]
"""

from __future__ import annotations


class HintState:
    """依最近的指令決定要送哪些提示（純邏輯，方便測試）。"""

    def __init__(self, rot_v_max: float = 0.08, rot_w_min: float = 0.1, still_after_s: float = 0.5,
                 cmd_timeout_s: float = 0.3, zero_eps: float = 0.01):
        self.rot_v_max, self.rot_w_min, self.still_after = rot_v_max, rot_w_min, still_after_s
        self.cmd_timeout, self.eps = cmd_timeout_s, zero_eps
        self.v = self.w = 0.0
        self.t_cmd = -1e9
        self.zero_since: float | None = None
        self.moved = False

    def on_cmd(self, v: float, w: float, now: float) -> None:
        self.v, self.w, self.t_cmd = v, w, now

    def tick(self, now: float) -> tuple[bool, bool]:
        """回傳 (rotating, stationary)。"""
        v, w = (self.v, self.w) if now - self.t_cmd <= self.cmd_timeout else (0.0, 0.0)
        zero = abs(v) < self.eps and abs(w) < self.eps
        if zero:
            self.zero_since = self.zero_since if self.zero_since is not None else now
        else:
            self.zero_since = None
            self.moved = True
        rotating = abs(v) < self.rot_v_max and abs(w) >= self.rot_w_min
        stationary = self.moved and zero and now - self.zero_since >= self.still_after
        return rotating, stationary


def main() -> int:
    import time

    import rclpy
    from geometry_msgs.msg import Twist
    from std_msgs.msg import Bool

    rclpy.init()
    node = rclpy.create_node("cmd_passthrough")
    hints = node.declare_parameter("hints", True).value
    state = HintState(node.declare_parameter("rot_v_max", 0.08).value, node.declare_parameter("rot_w_min", 0.1).value,
                      node.declare_parameter("still_after_s", 0.5).value)
    pub = node.create_publisher(Twist, "/cmd_vel", 10)
    rot_pub = node.create_publisher(Bool, "/ov_msckf/rotating_hint", 10)
    still_pub = node.create_publisher(Bool, "/ov_msckf/stationary_hint", 10)
    counts = {"rotating": 0, "stationary": 0}

    def on_cmd(msg: Twist) -> None:
        pub.publish(msg)
        state.on_cmd(msg.linear.x, msg.angular.z, time.monotonic())

    def tick() -> None:
        rotating, stationary = state.tick(time.monotonic())
        if rotating:
            rot_pub.publish(Bool(data=True))
            counts["rotating"] += 1
        if stationary:
            still_pub.publish(Bool(data=True))
            counts["stationary"] += 1

    node.create_subscription(Twist, "/cmd_vel_safe", on_cmd, 10)
    node.create_subscription(Twist, "/cmd_vel_teleop", on_cmd, 10)   # 遙控（094）
    if hints:
        node.create_timer(0.05, tick)
    node.get_logger().warn("VIO 監測關閉：/cmd_vel_safe 直接轉給 /cmd_vel，VIO 發散時車子不會自動停"
                           + ("；依指令送原地轉 / 靜止提示" if hints else ""))
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        pub.publish(Twist())
        node.get_logger().info(f"送出原地轉提示 {counts['rotating']} 次、靜止提示 {counts['stationary']} 次")
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
