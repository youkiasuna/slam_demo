"""090 / 094 整合檢查：vio_guard recovery_motion=manual 強制失效後，遙控（/cmd_vel_teleop，0.25 / 0.8）和 Nav2（/cmd_vel_safe，0.20 / 0.30）
一直送，確認 VIO 回來前輸出 0、回來 2 s 後只放行遙控且限速（094：Nav2 的不能轉發）；失效前兩邊都轉發。
用法：source third_party/ws/install/setup.bash; .pixi/envs/default/bin/python tools/guard_manual_check.py（ROS_DOMAIN_ID 91，log：/tmp/guard_manual_check.log）"""
import time, rclpy, subprocess, os, signal
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
os.environ["ROS_DOMAIN_ID"] = "91"
g = subprocess.Popen(["python", "nav/vio_guard.py", "--ros-args", "-p", "recovery_motion:=manual", "-p", "test_fault_after_start_s:=3.0",
                      "-p", "openvins_match:=no_such_cfg_090", "-p", "use_sim_time:=false"],
                     stdout=open("/tmp/guard_manual_check.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
rclpy.init()
n = Node("guard_it")
pc = n.create_publisher(Twist, "/cmd_vel_teleop", 10); pn = n.create_publisher(Twist, "/cmd_vel_safe", 10); po = n.create_publisher(Odometry, "/slam/odom", 10)
out = []
n.create_subscription(Twist, "/cmd_vel", lambda m: out.append((time.time(), m.linear.x, m.angular.z)), 50)
time.sleep(4.0)   # 等 vio_guard 啟動
t0 = time.time()
while time.time() - t0 < 20:
    t = time.time() - t0
    c = Twist(); c.linear.x, c.angular.z = 0.25, 0.8; pc.publish(c)
    c = Twist(); c.linear.x, c.angular.z = 0.20, 0.3; pn.publish(c)
    if t < 2.0 or t > 10.0:
        o = Odometry(); o.header.stamp = n.get_clock().now().to_msg(); o.header.frame_id = "odom"; po.publish(o)
    rclpy.spin_once(n, timeout_sec=0.05)
os.killpg(g.pid, signal.SIGTERM)
for a, b in [(0, 2.5), (5, 9.5), (10.5, 11.8), (12.6, 20)]:
    seg = [(v, w) for ts, v, w in out if a <= ts - t0 < b]
    print(f"{a:4.1f}–{b:4.1f} s: n={len(seg):3d}  指令={sorted(set((round(v, 2), round(w, 2)) for v, w in seg))}")
