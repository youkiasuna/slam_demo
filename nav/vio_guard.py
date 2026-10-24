"""VIO 健康監測與失效恢復（指令鏈最後一關）。

指令鏈：collision monitor → /cmd_vel_safe → vio_guard → /cmd_vel

偵測：比較 VIO 估計的車速（/slam/odom）與實際下達的速度指令。單目 VIO 發散時常見「車子停了，VIO 還以為在動」
（更新紀錄 013：指令 0、VIO 估計 0.35–0.38 m/s）。視窗內兩者平均差持續超過門檻，或 VIO 輸出中斷，就判定失效。

從建圖圈開始就監測（更新紀錄 017）：建圖圈的資料收集駕駛也經過這裡，失效時一樣停車；
live_mapper 與 relocalizer 收到 reset 後丟掉失效前 rollback_s 秒的地圖資料與關鍵幀。

恢復：
  1. 指令歸零，發布 /vio_guard/reset
  2. 結束目前的 OpenVINS（閉環腳本用迴圈包住它，會自動重啟；車子靜止時由 ZUPT 初始化）
  3. slam_tf_bridge 收到 reset 後重新計算高度修正、等待重新錨定；relocalizer 進入全域模式求絕對位姿
  4. 收到 /slam/anchored 後恢復輸出、清除 costmap；recover_timeout_s 內沒重新錨定就從 1. 重來

注意：OpenVINS 原版在「靜止中初始化、之後一直 ZUPT」時不會發布位姿（initialized() 要等第一次 MSCKF 更新），
恢復時車子是停著的，需要 patches/open_vins_zupt_output.patch。
"""

from __future__ import annotations

import os
import signal
from collections import deque
from pathlib import Path

import rclpy
from geometry_msgs.msg import Twist
from nav2_msgs.srv import ClearEntireCostmap
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, Empty, String


class SpeedMismatchDetector:
    """在 window_s 秒的視窗內，若 VIO 速度平均比指令速度平均多出 margin 以上（且視窗資料足夠），判定失效。"""

    def __init__(self, window_s: float = 1.5, margin: float = 0.15, min_samples: int = 10):
        self.window_s, self.margin, self.min_samples = window_s, margin, min_samples
        self.vio: deque[tuple[float, float]] = deque()
        self.cmd: deque[tuple[float, float]] = deque()

    def add_vio(self, t: float, speed: float) -> None:
        self.vio.append((t, speed))
        self._trim(t)

    def add_cmd(self, t: float, speed: float) -> None:
        self.cmd.append((t, speed))
        self._trim(t)

    def _trim(self, now: float) -> None:
        for q in (self.vio, self.cmd):
            while q and now - q[0][0] > self.window_s:
                q.popleft()

    def reset(self) -> None:
        self.vio.clear()
        self.cmd.clear()

    def faulty(self) -> bool:
        if len(self.vio) < self.min_samples or len(self.cmd) < 3:
            return False
        # 視窗要涵蓋足夠的時間，避免剛開始資料太少就誤判
        if self.vio[-1][0] - self.vio[0][0] < 0.8 * self.window_s:
            return False
        mean_vio = sum(s for _, s in self.vio) / len(self.vio)
        mean_cmd = sum(s for _, s in self.cmd) / len(self.cmd)
        return mean_vio - mean_cmd > self.margin


def kill_matching(match: str, sig: int = signal.SIGTERM) -> list[int]:
    """結束命令列含 run_subscribe_msckf 與 match 的程序。
    不用 pkill -f：本節點的參數也含同一個設定檔路徑，會把自己一起殺掉。"""
    killed = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) == os.getpid():
            continue
        try:
            cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if "run_subscribe_msckf" in cmd and match in cmd and "vio_guard" not in cmd:
            try:
                os.kill(int(d.name), sig)
                killed.append(int(d.name))
            except OSError:
                pass
    return killed


def still_alive(pids: list[int]) -> list[int]:
    alive = []
    for pid in pids:
        try:
            os.kill(pid, 0)
            alive.append(pid)
        except OSError:
            pass
    return alive


class VioGuard(Node):
    def __init__(self) -> None:
        super().__init__("vio_guard")
        self.declare_parameter("window_s", 1.5)
        self.declare_parameter("margin_mps", 0.15)
        self.declare_parameter("stale_s", 1.0)
        self.declare_parameter("openvins_match", "")   # pkill -f 用的字串（例如這次的 estimator_config 路徑）
        self.declare_parameter("startup_grace_s", 20.0)
        self.declare_parameter("recover_timeout_s", 60.0)   # 恢復期間這麼久沒重新錨定，就再重啟一次 OpenVINS
        # 測試用：導航開始後幾秒強制觸發一次失效。允許整數或浮點數（命令列傳 40 會被當成整數）
        self.declare_parameter("test_fault_after_nav_s", -1.0, ParameterDescriptor(dynamic_typing=True))
        # 測試用：節點啟動（建圖圈開始）後幾秒強制觸發一次失效，測建圖圈中的恢復
        self.declare_parameter("test_fault_after_start_s", -1.0, ParameterDescriptor(dynamic_typing=True))
        g = lambda n: self.get_parameter(n).value
        self.detector = SpeedMismatchDetector(g("window_s"), g("margin_mps"))
        self.stale_s, self.match, self.grace = g("stale_s"), g("openvins_match"), g("startup_grace_s")
        self.recover_timeout = g("recover_timeout_s")
        self.recover_started = None
        self.test_fault_after = float(g("test_fault_after_nav_s"))
        self.test_fault_start = float(g("test_fault_after_start_s"))
        self.nav_started = None
        self.state = "ok"
        self.last_vio = None
        self.started = None
        self.faults = 0
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.reset_pub = self.create_publisher(Empty, "/vio_guard/reset", 10)
        # 狀態用 transient local：晚訂閱的節點（例如目標執行器）也能拿到最新狀態
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.state_pub = self.create_publisher(String, "/vio_guard/state", latched)
        self.create_subscription(Twist, "/cmd_vel_safe", self.on_cmd, 10)
        self.create_subscription(Odometry, "/slam/odom", self.on_odom, 20)
        self.create_subscription(Bool, "/slam/anchored", self.on_anchored, 10)
        self.create_subscription(Empty, "/vio_guard/nav_started", lambda _m: setattr(self, "nav_started", self.now()), 10)
        # 重新錨定後清掉 costmap：恢復期間累積的障礙物位置是錯的
        self.clear_clients = [self.create_client(ClearEntireCostmap, f"/{c}/clear_entirely_{c}")
                              for c in ("global_costmap", "local_costmap")]
        self.create_timer(0.1, self.tick)

    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def on_odom(self, msg: Odometry) -> None:
        t = self.now()
        self.last_vio = t
        v = msg.twist.twist.linear
        if self.state == "ok":
            self.detector.add_vio(t, (v.x ** 2 + v.y ** 2) ** 0.5)

    def on_cmd(self, msg: Twist) -> None:
        if self.state != "ok":
            self.pub.publish(Twist())
            return
        self.detector.add_cmd(self.now(), abs(msg.linear.x))
        self.pub.publish(msg)

    def on_anchored(self, msg: Bool) -> None:
        if msg.data and self.state == "recovering":
            self.state = "ok"
            self.detector.reset()
            for c in self.clear_clients:
                if c.service_is_ready():
                    c.call_async(ClearEntireCostmap.Request())
            self.get_logger().info("已重新錨定，清除 costmap，恢復導航")

    def tick(self) -> None:
        t = self.now()
        if t <= 0:
            return
        if self.started is None:
            self.started = t
        self.state_pub.publish(String(data=self.state))
        if self.state == "recovering" and t - self.recover_started > self.recover_timeout:
            self.trigger(f"{self.recover_timeout:.0f} 秒內沒有重新錨定")
            return
        if self.state != "ok" or t - self.started < self.grace:
            return
        if (self.test_fault_after >= 0 and self.nav_started is not None
                and t - self.nav_started >= self.test_fault_after):
            self.test_fault_after = -1.0
            self.trigger("測試用強制失效")
            return
        if self.test_fault_start >= 0 and t - self.started >= self.test_fault_start:
            self.test_fault_start = -1.0
            self.trigger("測試用強制失效（建圖圈）")
            return
        stale = self.last_vio is not None and t - self.last_vio > self.stale_s
        if stale or self.detector.faulty():
            self.trigger("VIO 輸出中斷" if stale else "VIO 速度與指令不符")

    def trigger(self, reason: str) -> None:
        self.faults += 1
        self.state = "recovering"
        self.recover_started = self.now()
        self.state_pub.publish(String(data=self.state))   # 立刻通知，不等下一個 tick
        self.pub.publish(Twist())
        self.get_logger().error(f"{reason}，判定 VIO 失效（第 {self.faults} 次）：停車並重啟 OpenVINS")
        self.reset_pub.publish(Empty())
        if self.match:
            pids = kill_matching(self.match)
            self.get_logger().info(f"已結束 OpenVINS 程序：{pids}")
            # OpenVINS 收到 SIGTERM 後偶爾卡在結束流程（glibc tpp.c 錯誤）沒有退出，閉環腳本的迴圈已經啟動新的一份；
            # 舊的若還在發布位姿，兩份互相干擾，重新定位一直失敗（gt_m1b 第 3 次連續失效 13 次，更新紀錄 017）
            timer = None

            def force_kill() -> None:
                timer.cancel()
                alive = still_alive(pids)
                for pid in alive:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except OSError:
                        pass
                if alive:
                    self.get_logger().warn(f"OpenVINS 程序 {alive} 收到 SIGTERM 3 秒後仍未結束，已強制結束")
            timer = self.create_timer(3.0, force_kill)
        self.detector.reset()
        self.last_vio = None


def main() -> int:
    rclpy.init()
    node = VioGuard()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.get_logger().info(f"失效次數 {node.faults}")
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
