"""離線重播時依錄影裡的 /cmd_vel 送 OpenVINS 的原地轉 / 靜止提示（實車即時跑時 nav/cmd_passthrough.py 送的，更新紀錄 072 / 074）。

規則和 nav/cmd_passthrough.HintState 相同：|v| < 0.08 且 |w| ≥ 0.1 → 原地轉；動過之後指令歸零滿 0.5 s → 靜止。
播放到的錄影時間用 /imu/data 的 header 時間（run_openvins.sh 播錄影時一起播 IMU）。
指令先從錄影讀出來存成 <bag>/../cmd_vel.npy（下次直接用，47 GB 的錄影不用每次掃）。

  python tools/hint_replay.py <bag 目錄> [rot|rot_still]
"""

from __future__ import annotations

import bisect
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "nav"))


def load_cmds(bag: Path) -> np.ndarray:
    cache = bag.parent / "cmd_vel.npy"
    if cache.exists():
        return np.load(cache)
    from bag_utils import read_timed
    rows = [(tn * 1e-9, m.linear.x, m.angular.z) for _, tn, m in read_timed(bag, ["/cmd_vel"])]
    arr = np.array(rows, dtype=np.float64).reshape(-1, 3)
    np.save(cache, arr)
    return arr


def main() -> int:
    bag, mode = Path(sys.argv[1]), (sys.argv[2] if len(sys.argv) > 2 else "rot_still")
    cmds = load_cmds(bag)
    ct = cmds[:, 0].tolist()
    import rclpy
    from cmd_passthrough import HintState
    from sensor_msgs.msg import Imu
    from std_msgs.msg import Bool
    rclpy.init()
    n = rclpy.create_node("hint_replay")
    rot_pub = n.create_publisher(Bool, "/ov_msckf/rotating_hint", 10)
    still_pub = n.create_publisher(Bool, "/ov_msckf/stationary_hint", 10)
    hs = HintState()
    st = {"t": None, "rot": 0, "still": 0, "i": -1}
    n.create_subscription(Imu, "/imu/data", lambda m: st.__setitem__("t", m.header.stamp.sec + m.header.stamp.nanosec * 1e-9), 200)

    def tick():
        t = st["t"]
        if t is None:
            return
        i = bisect.bisect_right(ct, t) - 1
        if i >= 0 and i != st["i"]:
            st["i"] = i
            hs.on_cmd(cmds[i, 1], cmds[i, 2], cmds[i, 0])
        rotating, stationary = hs.tick(t)
        if rotating:
            rot_pub.publish(Bool(data=True))
            st["rot"] += 1
        if stationary and mode == "rot_still":
            still_pub.publish(Bool(data=True))
            st["still"] += 1

    n.create_timer(0.05, tick)
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        print(f"送出原地轉提示 {st['rot']} 次、靜止提示 {st['still']} 次", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
