# 用法：python mismatch.py <run 目錄> <地圖包目錄>：每次「VIO 速度與指令不符」前的視窗，比 VIO、指令、地板里程、陀螺儀、影像 PnP
import sys, re, math, pickle, numpy as np, cv2, rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
run, pkg = sys.argv[1], sys.argv[2]
ev = [float(m) for m in re.findall(r'\[(\d+\.\d+)\] \[vio_guard\]: VIO 速度與指令不符', open(run + '/vio_guard.log').read())]
if not ev: raise SystemExit
r = rosbag2_py.SequentialReader(); r.open(rosbag2_py.StorageOptions(uri=run + '/bag', storage_id='mcap'), rosbag2_py.ConverterOptions('cdr', 'cdr'))
types = {t.name: t.type for t in r.get_all_topics_and_types()}
want = ['/slam/odom', '/wheel/odom', '/cmd_vel', '/imu/data', '/camera/image_raw', '/camera/camera_info']
D = {k: [] for k in want}; K = None
while r.has_next():
    topic, data, t = r.read_next(); t /= 1e9
    if topic not in D or not any(e - 4.0 <= t <= e + 0.1 for e in ev) and topic != '/camera/camera_info': continue
    m = deserialize_message(data, get_message(types[topic]))
    if topic == '/camera/camera_info': K = np.array(m.k).reshape(3, 3); continue
    if topic == '/slam/odom': D[topic].append((t, m.pose.pose.position.x, m.pose.pose.position.y, m.twist.twist.linear.x, m.twist.twist.linear.y))
    elif topic == '/wheel/odom': D[topic].append((t, m.twist.twist.linear.x))
    elif topic == '/cmd_vel': D[topic].append((t, m.linear.x, m.angular.z))
    elif topic == '/imu/data': D[topic].append((t, m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z))
    else: D[topic].append((t, np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, :m.width * 3].reshape(m.height, m.width, 3).copy()))
kfs = pickle.load(open(pkg + '/keyframes.pkl', 'rb'))['keyframes']
orb = cv2.ORB_create(1500); bf = cv2.BFMatcher(cv2.NORM_HAMMING)
def pnp(img):
    kp, des = orb.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), None)
    if des is None: return None
    sc = []
    for kf in kfs:
        g = [a for a, b in (p for p in bf.knnMatch(des, kf['descriptors'], k=2) if len(p) == 2)
             if a.distance < 0.75 * b.distance and np.isfinite(kf['points_map'][a.trainIdx]).all()]
        sc.append((len(g), [kf['points_map'][a.trainIdx] for a in g], [kp[a.queryIdx].pt for a in g]))
    sc.sort(key=lambda x: -x[0])
    o = np.array([p for s in sc[:4] for p in s[1]]); i = np.array([p for s in sc[:4] for p in s[2]])
    if len(o) < 30: return None
    ok, rv, tv, inl = cv2.solvePnPRansac(o, i, K, None, reprojectionError=3.0, iterationsCount=500, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl) < 30: return None
    R = cv2.Rodrigues(rv)[0]; c = (-R.T @ tv)[:, 0]
    return (c[:2], len(inl)) if -0.05 < c[2] < 0.35 else None
for n, e in enumerate(ev, 1):
    a, b = e - 2.0, e
    sel = {k: [x for x in v if a <= x[0] <= b] for k, v in D.items()}
    od, wh, cm, im, img = sel['/slam/odom'], sel['/wheel/odom'], sel['/cmd_vel'], sel['/imu/data'], sel['/camera/image_raw']
    mean = lambda v: float(np.mean(v)) if len(v) else float('nan')
    path = lambda pts: float(sum(math.dist(p, q) for p, q in zip(pts, pts[1:])))
    # VIO：每 0.1 s 取一點算路徑長
    s = od[::4]; vio_d = path([(x[1], x[2]) for x in s])
    floor_d = mean([abs(x[1]) for x in wh]) * (b - a)
    cmd_v = mean([abs(x[1]) for x in cm]); cmd_w = mean([abs(x[2]) for x in cm])
    gyro = mean([math.sqrt(x[1] ** 2 + x[2] ** 2 + x[3] ** 2) for x in im])
    line = (f'#{n} t={e:.1f}: 2 s 內 指令 {cmd_v:.2f} m/s、{cmd_w:.2f} rad/s | 陀螺儀 {gyro:.2f} rad/s | '
            f'VIO 走 {vio_d:.2f} m（直線 {math.dist((od[0][1], od[0][2]), (od[-1][1], od[-1][2])) if od else float("nan"):.2f}）| 地板里程 {floor_d:.2f} m')
    P = [(x[0], pnp(x[1])) for x in img[::3]]; P = [(t, p) for t, p in P if p is not None]
    if len(P) >= 2 and P[-1][0] - P[0][0] > 0.8:
        (t0, p0), (t1, p1) = P[0], P[-1]
        v0 = min(od, key=lambda x: abs(x[0] - t0)); v1 = min(od, key=lambda x: abs(x[0] - t1))
        line += f' | {t1 - t0:.1f} s 內直線位移：影像 PnP {math.dist(p0[0], p1[0]):.2f} m（內點 {p0[1]}、{p1[1]}）、VIO {math.dist(v0[1:3], v1[1:3]):.2f} m'
    else:
        line += f' | 影像 PnP 不夠（{len(P)} 張）'
    print(line)
