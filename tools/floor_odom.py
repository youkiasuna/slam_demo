"""地板視覺里程計（075）：鏡頭離地高度與俯仰已知 → 追蹤地板特徵點、投影到地面、相鄰畫面做 2D 剛體對齊
→ 車身速度（公尺尺度，不靠 IMU）。

用途：
1. 實車沒有真值時當參考速度（評估 VIO 尺度，`FloorOdometry` 直接用）。
2. 當成「看畫面的輪速計」：ROS 節點發布 `/wheel/odom`（twist.linear.x = 車身前進速度），OpenVINS 的 `use_wheel` 吃它
   （`scripts/run_openvins.sh` 的 `OV_FLOOR=1`）。

限制：地板要有紋理、鏡頭前 2 m 內要看得到地板；擋住、反光、地面不平時會錯（RANSAC 內點太少時不輸出）。
2026-11-24 錄影上驗證：量到的轉速和陀螺儀 z 一致（0.86 / 0.85 rad/s），指令 0.25 m/s 時 0.20–0.28 m/s（11-18 捲尺量約 0.25）。

ROS 節點用法：
  python tools/floor_odom.py --ros-args -p manifest:=<car.json> [-p use_sim_time:=true] [-p csv:=<輸出.csv>] [-p threads:=1]
直接讀錄影（不用播放，給 tools/eval_real_vio.py 當參考速度）：
  python tools/floor_odom.py --bag outputs/real/<run>/bag [--manifest <car.json>] [--start 秒 --duration 秒] [--out <run>/floor_odom.csv]
CSV 欄位：t_mid, dt, v_fwd, v_lat, yaw_rate, inliers, points（時間是畫面 header 時間）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class FloorGeometry:
    fx: float
    fy: float
    cx: float
    cy: float
    pitch_up: float          # 鏡頭往上仰（rad；car.json camera.rpy_in_base_deg 的 pitch 取負號）
    height: float            # 鏡頭離地（m）
    cam_x: float = 0.0       # 鏡頭在 base_link 的位置（m），換算車身中心的速度用
    cam_y: float = 0.0
    roll: float = 0.0        # camera_link 相對 base_link 的 roll / yaw（rad，URDF rpy）；都是 0 時用只有俯仰的公式（075 的行為）
    yaw: float = 0.0

    @classmethod
    def from_manifest(cls, m: dict) -> "FloorGeometry":
        """俯仰取 camera.rpy_in_base_deg（模擬：pitch_deg），roll / yaw 不用（075：car.yaml 的 roll −1.22° 是相機–IMU 校正量的，
        混了 IMU 傾斜，算進地板投影時直走側向偏差 −1.3% → −5%）。camera.floor_rpy_deg（078，地板自我校正）有的話整組用它。"""
        c = m["camera"]
        x, y, z = m["camera_xyz_in_base"]
        h = m.get("base_height", 0.0) + z
        if c.get("floor_rpy_deg") is not None:
            r, pch, yw = (math.radians(v) for v in c["floor_rpy_deg"])
            return cls(c["fx"], c["fy"], c["cx"], c["cy"], -pch, h, x, y, r, yw)
        pitch = c["rpy_in_base_deg"][1] if c.get("rpy_in_base_deg") is not None else c["pitch_deg"]
        return cls(c["fx"], c["fy"], c["cx"], c["cy"], math.radians(-pitch), h, x, y)

    @property
    def horizon_v(self) -> float:
        return self.cy + self.fy * math.tan(self.pitch_up)

    def to_ground(self, uv: np.ndarray) -> np.ndarray:
        """像素 (N, 2) → 鏡頭正下方為原點的地面座標 (N, 2)：（前, 左），m（base_link 軸向）。地平線以上的點給 NaN。"""
        xc = (uv[:, 0] - self.cx) / self.fx
        yc = (uv[:, 1] - self.cy) / self.fy
        if self.roll == 0.0 and self.yaw == 0.0:
            down = yc * math.cos(self.pitch_up) - math.sin(self.pitch_up)
            fwd = yc * math.sin(self.pitch_up) + math.cos(self.pitch_up)
            s = np.where(down > 1e-3, self.height / np.maximum(down, 1e-3), np.nan)
            return np.c_[s * fwd, -s * xc]
        from frames import R_BASE_OPTICAL, rot_rpy
        rb = np.c_[xc, yc, np.ones(len(xc))] @ (rot_rpy(self.roll, -self.pitch_up, self.yaw) @ R_BASE_OPTICAL).T
        down = -rb[:, 2]
        s = np.where(down > 1e-3, self.height / np.maximum(down, 1e-3), np.nan)
        return np.c_[s * rb[:, 0], s * rb[:, 1]]


@dataclass
class FloorStep:
    t_mid: float             # 兩張畫面時間的中點（速度是這段的平均）
    dt: float
    v_fwd: float             # 車身中心（base_link）在前一張畫面座標的速度，m/s
    v_lat: float
    yaw_rate: float          # rad/s，往左為正
    inliers: int
    points: int


class FloorOdometry:
    def __init__(self, geom: FloorGeometry, max_range_m: float = 2.0, min_inliers: int = 30,
                 margin_px: int = 60, ransac_m: float = 0.01, max_dt: float = 0.3):
        self.g = geom
        self.max_range, self.min_inliers, self.ransac, self.max_dt = max_range_m, min_inliers, ransac_m, max_dt
        self.v_top = int(geom.horizon_v + margin_px)     # 地平線下 margin 以下才當地板
        self.prev: tuple[np.ndarray, float] | None = None
        self.mask: np.ndarray | None = None

    def update(self, gray: np.ndarray, stamp: float) -> FloorStep | None:
        prev, self.prev = self.prev, (gray, stamp)
        if prev is None:
            return None
        pg, pt = prev
        dt = stamp - pt
        if not 0.0 < dt <= self.max_dt:
            return None
        if self.mask is None or self.mask.shape != gray.shape:
            h, w = gray.shape
            self.mask = np.zeros_like(gray)
            self.mask[min(max(self.v_top, 0), h - 1):h - 10, 20:w - 20] = 255
        p0 = cv2.goodFeaturesToTrack(pg, 300, 0.01, 8, mask=self.mask)
        if p0 is None or len(p0) < self.min_inliers:
            return None
        p1, ok, _ = cv2.calcOpticalFlowPyrLK(pg, gray, p0, None, winSize=(21, 21), maxLevel=3)
        p0b, okb, _ = cv2.calcOpticalFlowPyrLK(gray, pg, p1, None, winSize=(21, 21), maxLevel=3)
        good = (ok[:, 0] == 1) & (okb[:, 0] == 1) & (np.linalg.norm(p0b - p0, axis=2)[:, 0] < 0.5) \
            & (p1[:, 0, 1] > self.v_top - 10)
        a, b = self.g.to_ground(p0[good, 0]), self.g.to_ground(p1[good, 0])
        keep = np.isfinite(a).all(1) & np.isfinite(b).all(1) & (a[:, 0] < self.max_range) & (b[:, 0] < self.max_range)
        a, b = a[keep], b[keep]
        if len(a) < self.min_inliers:
            return None
        m, inl = cv2.estimateAffinePartial2D(a.astype(np.float32), b.astype(np.float32), method=cv2.RANSAC,
                                             ransacReprojThreshold=self.ransac)
        if m is None or int(inl.sum()) < self.min_inliers:
            return None
        # 地面點：b = R(−φ) · (a − T)，φ / T 是鏡頭（地面投影）在前一張座標的轉角 / 位移
        phi = -math.atan2(m[1, 0], m[0, 0])
        c, s = math.cos(phi), math.sin(phi)
        tx, ty = -(c * m[0, 2] - s * m[1, 2]), -(s * m[0, 2] + c * m[1, 2])
        w = phi / dt
        # 鏡頭速度 → 車身中心速度：v_base = v_cam − ω × r_cam（r_cam = 鏡頭在 base_link 的位置）
        v_fwd = tx / dt + w * self.g.cam_y
        v_lat = ty / dt - w * self.g.cam_x
        return FloorStep(pt + dt / 2, dt, v_fwd, v_lat, w, int(inl.sum()), len(a))


def to_gray(msg) -> np.ndarray:
    img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, -1)
    if img.shape[2] == 1:
        return img[:, :, 0]
    return cv2.cvtColor(np.ascontiguousarray(img[:, :, :3]), cv2.COLOR_RGB2GRAY if msg.encoding == "rgb8" else cv2.COLOR_BGR2GRAY)


CSV_HEADER = "t_mid,dt,v_fwd,v_lat,yaw_rate,inliers,points"


def save_csv(path, rows) -> None:
    np.savetxt(path, np.array(rows).reshape(-1, 7), delimiter=",", fmt="%.6f", header=CSV_HEADER, comments="")


def run_bag(argv: list[str]) -> int:
    """直接讀錄影的 /camera/image_raw 算地板里程，存 CSV。"""
    import argparse
    import json
    from pathlib import Path

    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Image

    ap = argparse.ArgumentParser(description="地板視覺里程計（讀錄影）")
    ap.add_argument("--bag", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, help="預設 <bag>/../car/car.json")
    ap.add_argument("--start", type=float, default=0.0, help="從錄影開始後第幾秒")
    ap.add_argument("--duration", type=float, default=0.0, help="0 = 到結束")
    ap.add_argument("--out", type=Path, help="預設 <bag>/../floor_odom.csv")
    ap.add_argument("--threads", type=int, default=2, help="OpenCV 執行緒數（預設 2；不限時一支會吃 4–5 核）")
    a = ap.parse_args(argv)
    cv2.setNumThreads(a.threads)
    man = a.manifest or a.bag.parent / "car" / "car.json"
    out = a.out or a.bag.parent / "floor_odom.csv"
    odo = FloorOdometry(FloorGeometry.from_manifest(json.loads(man.read_text())))
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=str(a.bag), storage_id="mcap"), rosbag2_py.ConverterOptions("cdr", "cdr"))
    t0 = r.get_metadata().starting_time.nanoseconds
    r.set_filter(rosbag2_py.StorageFilter(topics=["/camera/image_raw"]))
    if a.start > 0:
        r.seek(int(t0 + a.start * 1e9))
    stop = t0 + (a.start + a.duration) * 1e9 if a.duration > 0 else float("inf")
    rows, n = [], 0
    while r.has_next():
        _, raw, t_ns = r.read_next()
        if t_ns > stop:
            break
        msg = deserialize_message(raw, Image)
        n += 1
        st = odo.update(to_gray(msg), msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)
        if st is not None:
            rows.append((st.t_mid, st.dt, st.v_fwd, st.v_lat, st.yaw_rate, st.inliers, st.points))
    save_csv(out, rows)
    path = sum(abs(x[2]) * x[1] for x in rows)
    print(f"畫面 {n} 張、輸出 {len(rows)} 筆、前進路程 {path:.2f} m → {out}")
    return 0


def main() -> int:
    import json

    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image

    from phone.phone_bridge import ros_stamp  # noqa: E402

    class FloorOdomNode(Node):
        def __init__(self) -> None:
            super().__init__("floor_odom")
            manifest = self.declare_parameter("manifest", "").value
            self.csv_path = self.declare_parameter("csv", "").value
            cv2.setNumThreads(int(self.declare_parameter("threads", 1).value))   # 上車和 OpenVINS 搶 CPU，預設 1
            self.odo = FloorOdometry(FloorGeometry.from_manifest(json.load(open(manifest))))
            self.pub = self.create_publisher(Odometry, "/wheel/odom", 50)
            self.create_subscription(Image, "/camera/image_raw", self.on_image,
                                     QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
            self.rows: list[tuple] = []
            self.n_img = 0
            self.get_logger().info(f"地板里程就緒：地平線 v {self.odo.g.horizon_v:.0f}、鏡頭離地 {self.odo.g.height:.3f} m")

        def on_image(self, msg: Image) -> None:
            self.n_img += 1
            step = self.odo.update(to_gray(msg), msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)
            if step is None:
                return
            out = Odometry()
            out.header.stamp = ros_stamp(step.t_mid)
            out.header.frame_id, out.child_frame_id = "odom", "base_link"
            out.twist.twist.linear.x, out.twist.twist.linear.y, out.twist.twist.angular.z = step.v_fwd, step.v_lat, step.yaw_rate
            self.pub.publish(out)
            if self.csv_path:
                self.rows.append((step.t_mid, step.dt, step.v_fwd, step.v_lat, step.yaw_rate, step.inliers, step.points))

        def save(self) -> None:
            if self.csv_path and self.rows:
                save_csv(self.csv_path, self.rows)
            self.get_logger().info(f"畫面 {self.n_img} 張、輸出 {len(self.rows) if self.csv_path else '-'} 筆")

    rclpy.init()
    node = FloorOdomNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, Exception):
        pass
    finally:
        node.save()
        try:
            node.destroy_node()
            rclpy.try_shutdown()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    raise SystemExit(run_bag(sys.argv[1:]) if "--bag" in sys.argv else main())
