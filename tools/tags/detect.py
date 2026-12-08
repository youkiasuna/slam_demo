"""用法：.pixi/envs/default/bin/python tools/tags/detect.py <run>/bag <run>/tags_det.npz <黑框邊長 m>
從 bag 的 /camera/image_raw 偵測 AprilTag 36h11，算每次偵測的相機座標 3D 位置（PnP），存 npz。"""
import sys
import numpy as np, cv2, rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image, CameraInfo

bag, out, size = sys.argv[1], sys.argv[2], float(sys.argv[3])
r = rosbag2_py.SequentialReader()
r.open(rosbag2_py.StorageOptions(uri=bag, storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
r.set_filter(rosbag2_py.StorageFilter(topics=["/camera/image_raw", "/camera/camera_info"]))
det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), cv2.aruco.DetectorParameters())
h = size / 2
obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float64)
K = D = None
rows = []
n = 0
while r.has_next():
    topic, data, ts = r.read_next()
    if topic == "/camera/camera_info":
        if K is None:
            m = deserialize_message(data, CameraInfo)
            K = np.array(m.k).reshape(3, 3); D = np.array(m.d) if len(m.d) else np.zeros(5)
        continue
    if K is None:
        continue
    m = deserialize_message(data, Image)
    n += 1
    img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY if m.encoding.lower().startswith("rgb") else cv2.COLOR_BGR2GRAY) if img.shape[2] == 3 else img[:, :, 0]
    corners, ids, _ = det.detectMarkers(g)
    if ids is None:
        continue
    for c, i in zip(corners, ids.ravel()):
        c = c.reshape(4, 2).astype(np.float64)
        ok, rv, tv = cv2.solvePnP(obj, c, K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            continue
        side_px = np.mean(np.linalg.norm(c - np.roll(c, 1, 0), axis=1))
        rows.append((ts / 1e9, int(i), *tv.ravel(), *rv.ravel(), side_px, *c.mean(0)))
a = np.array(rows)
np.savez(out, det=a, K=K, D=D, frames=n)
print(f"影像 {n} 張、偵測 {len(a)} 次")
if len(a):
    for i in np.unique(a[:, 1]).astype(int):
        s = a[a[:, 1] == i]
        print(f"ID {i:2d}: {len(s):4d} 次  距離 {np.linalg.norm(s[:, 2:5], axis=1).min():.2f}–{np.linalg.norm(s[:, 2:5], axis=1).max():.2f} m  最小邊長 {s[:, 8].min():.0f} px")
