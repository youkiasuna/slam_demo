"""鍵盤遙控（實車建圖圈用，更新紀錄 060）：在終端按鍵開車，發布 Twist。

按住 w / s 前進 / 後退，a / d 左轉 / 右轉（可同時按方向鍵組合：w 後 a），空白鍵立刻停；放開超過 deadman_s 秒自動停（死人開關）。
z / x 調整最高速度。q 或 Ctrl+C 離開（離開前送 0）。

預設發到 /cmd_vel_teleop：經過 vio_guard（VIO 失效時停車、等恢復；manual 恢復時只轉發這個 topic，094）再到 /cmd_vel → esp32_bridge。
不跑 vio_guard 時給 --topic /cmd_vel。

  pixi run python hw/teleop_key.py [--topic /cmd_vel_teleop] [--max-v 0.25] [--max-w 0.8]
"""

from __future__ import annotations

import argparse
import select
import sys
import termios
import time
import tty

KEYS = {"w": (1, 0), "s": (-1, 0), "a": (0, 1), "d": (0, -1),
        "\x1b[A": (1, 0), "\x1b[B": (-1, 0), "\x1b[D": (0, 1), "\x1b[C": (0, -1)}


class TeleopState:
    """按鍵 → (v, w)。同一軸最後按的方向生效，另一軸保留到它自己逾時；deadman_s 內沒按該軸就歸 0。"""

    def __init__(self, max_v: float, max_w: float, deadman_s: float = 0.6):
        self.max_v, self.max_w, self.deadman = max_v, max_w, deadman_s
        self.lin = self.ang = 0
        self.t_lin = self.t_ang = -1e9

    def key(self, k: str, now: float) -> None:
        if k == " ":
            self.lin = self.ang = 0
        elif k in KEYS:
            dl, da = KEYS[k]
            if dl:
                self.lin, self.t_lin = dl, now
            if da:
                self.ang, self.t_ang = da, now
        elif k == "z":
            self.max_v = max(0.05, self.max_v - 0.05)
        elif k == "x":
            self.max_v = min(0.5, self.max_v + 0.05)

    def command(self, now: float) -> tuple[float, float]:
        if now - self.t_lin > self.deadman:
            self.lin = 0
        if now - self.t_ang > self.deadman:
            self.ang = 0
        return self.lin * self.max_v, self.ang * self.max_w


def read_key(timeout: float) -> str | None:
    if not select.select([sys.stdin], [], [], timeout)[0]:
        return None
    k = sys.stdin.read(1)
    if k == "\x1b" and select.select([sys.stdin], [], [], 0.01)[0]:
        k += sys.stdin.read(2)
    return k


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--topic", default="/cmd_vel_teleop")
    parser.add_argument("--max-v", type=float, default=0.25, help="m/s")
    parser.add_argument("--max-w", type=float, default=0.8, help="rad/s")
    parser.add_argument("--rate", type=float, default=20.0)
    args = parser.parse_args()

    import rclpy
    from geometry_msgs.msg import Twist

    rclpy.init()
    node = rclpy.create_node("teleop_key")
    pub = node.create_publisher(Twist, args.topic, 10)
    state = TeleopState(args.max_v, args.max_w)
    old = termios.tcgetattr(sys.stdin)
    print(f"遙控 → {args.topic}：w/s 前後、a/d 左右、空白停、z/x 調速度、q 離開", flush=True)
    last_print = 0.0
    try:
        tty.setcbreak(sys.stdin.fileno())
        period = 1.0 / args.rate
        while rclpy.ok():
            k = read_key(period)
            now = time.monotonic()
            if k in ("q", "\x03"):
                break
            if k:
                state.key(k, now)
            v, w = state.command(now)
            msg = Twist()
            msg.linear.x, msg.angular.z = v, w
            pub.publish(msg)
            if now - last_print > 0.5:
                print(f"\r v {v:+.2f} m/s  w {w:+.2f} rad/s  最高 {state.max_v:.2f} m/s   ", end="", flush=True)
                last_print = now
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)
        pub.publish(Twist())
        print("\n停車，離開")
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
