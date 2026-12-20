# 整輪每 2 s 一窗（指令有在前進時），VIO、地板里程、指令車速的比例
import sys, math, numpy as np, rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
tot = []
for run in sys.argv[1:]:
    r = rosbag2_py.SequentialReader(); r.open(rosbag2_py.StorageOptions(uri=run + '/bag', storage_id='mcap'), rosbag2_py.ConverterOptions('cdr', 'cdr'))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    r.set_filter(rosbag2_py.StorageFilter(topics=['/slam/odom', '/wheel/odom', '/cmd_vel']))
    W = {}
    while r.has_next():
        topic, data, t = r.read_next(); t /= 1e9
        m = deserialize_message(data, get_message(types[topic])); w = W.setdefault(int(t // 2), {'o': [], 'w': [], 'c': []})
        if topic == '/slam/odom': w['o'].append((m.pose.pose.position.x, m.pose.pose.position.y))
        elif topic == '/wheel/odom': w['w'].append(abs(m.twist.twist.linear.x))
        else: w['c'].append(abs(m.linear.x))
    for w in W.values():
        if len(w['o']) < 40 or len(w['w']) < 15 or len(w['c']) < 10 or np.mean(w['c']) < 0.03: continue
        p = w['o'][::4]; v = sum(math.dist(a, b) for a, b in zip(p, p[1:])) / 2.0
        tot.append((np.mean(w['c']), v, np.mean(w['w'])))
a = np.array(tot); c, v, f = a.T
ok = f > 0.03
print(f'{len(a)} 窗：指令中位 {np.median(c):.3f}、VIO {np.median(v):.3f}、地板 {np.median(f):.3f} m/s')
for name, x in (('VIO / 指令', v / c), ('地板 / 指令', f / c), ('VIO / 地板', v[ok] / f[ok])):
    print(f'  {name}: 中位 {np.median(x):.2f}（25–75% {np.percentile(x,25):.2f}–{np.percentile(x,75):.2f}）')
for name, x in (('VIO - 指令 > 0.15', v - c), ('地板 - 指令 > 0.15', f - c)):
    print(f'  {name}: {np.mean(x > 0.15):.1%} 的窗')
