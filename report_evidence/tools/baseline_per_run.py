"""紀錄 131 的「平常行駛」比例（outputs/analysis_1216/baseline.py）逐 run 版：同樣的視窗定義，但每個 run 各存一份，
讓我們能反推原本的「5 輪、500 窗」是哪幾輪。視窗：每 2 s 一窗，要求 /slam/odom ≥ 40 筆、/wheel/odom ≥ 15 筆、/cmd_vel ≥ 10 筆，指令平均 ≥ 0.03 m/s；
VIO 速度 = 視窗內 /slam/odom 位置（每 4 筆取 1）的路徑長 / 2 s；地板速度 = |/wheel/odom twist.linear.x| 平均；指令 = |/cmd_vel linear.x| 平均。
輸出 CSV：run, window, cmd, vio, floor。
  pixi run python report_evidence/tools/baseline_per_run.py <run 資料夾名稱>... > out.csv
"""
import math
import os
import sys

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
print("run,window,cmd,vio,floor")
for name in sys.argv[1:]:
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=os.path.join(ROOT, "outputs/real", name, "bag"), storage_id="mcap"), rosbag2_py.ConverterOptions("cdr", "cdr"))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    use = [t for t in ("/slam/odom", "/wheel/odom", "/cmd_vel") if t in types]
    if len(use) < 3:
        print(f"# {name}: 缺 topic {set(('/slam/odom', '/wheel/odom', '/cmd_vel')) - set(use)}", file=sys.stderr)
        continue
    r.set_filter(rosbag2_py.StorageFilter(topics=use))
    cls = {t: get_message(types[t]) for t in use}
    W = {}
    while r.has_next():
        topic, data, t = r.read_next()
        t /= 1e9
        m = deserialize_message(data, cls[topic])
        w = W.setdefault(int(t // 2), {"o": [], "w": [], "c": []})
        if topic == "/slam/odom":
            w["o"].append((m.pose.pose.position.x, m.pose.pose.position.y))
        elif topic == "/wheel/odom":
            w["w"].append(abs(m.twist.twist.linear.x))
        else:
            w["c"].append(abs(m.linear.x))
    for k, w in sorted(W.items()):
        if len(w["o"]) < 40 or len(w["w"]) < 15 or len(w["c"]) < 10 or np.mean(w["c"]) < 0.03:
            continue
        p = w["o"][::4]
        v = sum(math.dist(a, b) for a, b in zip(p, p[1:])) / 2.0
        print(f"{name},{k},{np.mean(w['c']):.5f},{v:.5f},{np.mean(w['w']):.5f}")
