"""即時單目深度節點：RGB → 公尺深度（DA3，或蒸餾後的學生模型）→ 用 VIO 特徵點校正尺度 → 發布深度影像。

部署時取代 Gazebo 真值深度，讓建圖、障礙層、collision monitor、重新定位都只靠相機。
在 pixi depth 環境執行（同時有 ROS 與 PyTorch）：
  pixi run -e depth python depth/live_depth_node.py --ros-args -p use_sim_time:=true
  學生模型：再加 -p student_ckpt:=outputs/distill/<名稱>/best.pt，或設環境變數 DEPTH_STUDENT_CKPT（更新紀錄 016）

訂閱：/camera/image_raw、/camera/camera_info、/ov_msckf/points_slam、/ov_msckf/points_msckf、TF、/vio_guard/reset
校正用最近 points_window_s 秒累積的 VIO 3D 點（只用最新一筆時每張只有 4–8 個點投影得進畫面，更新紀錄 015）。
floor_manifest（074）：給 car.json 時改用地板逆深度校正（drive/depth_safety.floor_fit：鏡頭高度、俯仰已知，每張用地板擬合
  1/真實 = a/模型 + b），不靠 VIO 特徵點。2026-11-24 實車即時跑時車子靜止初始化，VIO 特徵點算出的比例 0.16（地板校正約 0.65–0.75），
  照它畫地圖障礙物會在實際距離的 1/4 處。
發布：/camera/depth_est（32FC1，frame camera_optical_frame，時間戳與輸入影像相同）
      /camera/depth_est/status（std_msgs/String，JSON：推論時間、校正係數、使用的特徵點數）
"""

from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Empty, String
from tf2_ros import Buffer, TransformException, TransformListener

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "depth"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
from da3_model import load_da3, predict_metric_depth  # noqa: E402
from rescale_depth import frame_scale  # noqa: E402
from nav.live_mapper import transform_to_matrix  # noqa: E402


class LiveDepth(Node):
    def __init__(self) -> None:
        super().__init__("live_depth")
        p = self.declare_parameter
        p("image_topic", "/camera/image_raw")
        p("camera_info_topic", "/camera/camera_info")
        p("output_topic", "/camera/depth_est")
        p("camera_frame", "camera_optical_frame")
        p("vio_frame", "vio_global")      # OpenVINS 的原始 global 座標（slam_tf_bridge 發布）；odom 已改成 z = 0 為地面
        p("rate_hz", 5.0)
        p("process_res", 378)   # VIO 校正後各解析度精度幾乎相同（更新紀錄 010），用最快的
        p("rescale", True)
        p("smoothing", 0.3)
        p("points_window_s", 1.0)   # 離線比較：0 s AbsRel 0.155、1 s 0.105、2 s 0.108、4 s 0.110（更新紀錄 015）
        # 空字串：DA3 Metric Large；否則用 depth/distill 訓練的學生模型。預設取環境變數，讓 run_nav_sim.sh 不用改就能切換
        p("student_ckpt", os.environ.get("DEPTH_STUDENT_CKPT", ""))
        p("torch_threads", 2)   # PyTorch 預設用滿所有核心，會和 OpenVINS 搶 CPU（更新紀錄 013）
        p("floor_manifest", "")
        g = lambda name: self.get_parameter(name).value
        self.camera_frame, self.vio_frame = g("camera_frame"), g("vio_frame")
        self.process_res, self.rescale, self.smoothing = g("process_res"), g("rescale"), g("smoothing")
        self.k = None
        self.latest_image = None
        self.points: deque[tuple[float, np.ndarray]] = deque()   # (時間戳, VIO global 座標的 3D 點)
        self.points_window = g("points_window_s")
        self.scale = None
        self.lock = threading.Lock()
        import cv2
        import torch
        cv2.setNumThreads(1)
        torch.set_num_threads(int(g("torch_threads")))
        torch.set_num_interop_threads(1)
        ckpt = g("student_ckpt")
        if ckpt:
            from distill.student import StudentDepth
            path = Path(ckpt) if Path(ckpt).is_absolute() else ROOT / ckpt
            self.get_logger().info(f"載入學生模型 {path}…")
            student = StudentDepth(path)
            self.predict = lambda rgb: student(rgb)
        else:
            self.get_logger().info("載入 DA3 Metric Large…")
            model = load_da3()
            self.predict = lambda rgb: predict_metric_depth(model, rgb, self.k, self.process_res)
        self.floor = None
        if g("floor_manifest"):
            from drive.depth_safety import FloorFitFilter, Geometry
            self.geo = Geometry.from_manifest(json.loads(Path(g("floor_manifest")).read_text(encoding="utf-8")))
            self.floor = FloorFitFilter()
            self.get_logger().info(f"尺度：地板逆深度校正（鏡頭離地 {self.geo.cam_height:.3f} m、往上仰 {math.degrees(self.geo.pitch_up):.2f}°）")
        self.tf_buffer = Buffer(cache_time=Duration(seconds=10.0))
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.pub = self.create_publisher(Image, g("output_topic"), qos_profile_sensor_data)
        self.status_pub = self.create_publisher(String, g("output_topic") + "/status", 10)
        self.create_subscription(CameraInfo, g("camera_info_topic"), self.on_info, 10)
        # 可靠傳送、只留最新一張（074：盡力傳送時 640×480 影像在實車上掉很多，見 drive/auto_drive.py）
        self.create_subscription(Image, g("image_topic"), self.on_image, QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE))
        for topic in ("/ov_msckf/points_slam", "/ov_msckf/points_msckf"):
            self.create_subscription(PointCloud2, topic, self.on_points, 10)
        # VIO 重啟後座標系換了，累積的點不能再用
        self.create_subscription(Empty, "/vio_guard/reset", lambda _m: self.points.clear(), 10)
        self.create_timer(1.0 / g("rate_hz"), self.tick)
        self.get_logger().info("就緒")

    def publish_depth(self, msg: Image, depth: np.ndarray) -> None:
        out = Image()
        out.header.stamp, out.header.frame_id = msg.header.stamp, self.camera_frame
        out.height, out.width = depth.shape
        out.encoding, out.is_bigendian, out.step = "32FC1", 0, depth.shape[1] * 4
        out.data = depth.astype(np.float32).tobytes()
        self.pub.publish(out)

    def on_info(self, msg: CameraInfo) -> None:
        if self.k is None:
            self.k = np.array(msg.k, dtype=np.float64).reshape(3, 3)

    def on_image(self, msg: Image) -> None:
        with self.lock:
            self.latest_image = msg

    def on_points(self, msg: PointCloud2) -> None:
        pts = point_cloud2.read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True)
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.points.append((t, np.asarray(pts, dtype=np.float64).reshape(-1, 3)))
        while self.points and t - self.points[0][0] > self.points_window:
            self.points.popleft()

    def tick(self) -> None:
        with self.lock:
            msg, self.latest_image = self.latest_image, None
        if msg is None or self.k is None:
            return
        t0 = time.perf_counter()
        img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, : msg.width * 3]
        rgb = img.reshape(msg.height, msg.width, 3)
        if msg.encoding == "bgr8":
            rgb = rgb[..., ::-1]
        depth = self.predict(np.ascontiguousarray(rgb))
        infer_ms = 1000 * (time.perf_counter() - t0)
        if self.floor is not None:
            from drive.depth_safety import apply_floor_fit, floor_fit
            fit = floor_fit(depth, self.geo)
            a, b = self.floor.update(fit)
            self.publish_depth(msg, apply_floor_fit(depth, a, b))
            self.status_pub.publish(String(data=json.dumps({"infer_ms": round(infer_ms, 1), "floor_a": round(a, 3), "floor_b": round(b, 3),
                                                            "fit_ok": fit is not None})))
            return
        raw, n = None, 0
        if self.rescale and self.points:
            try:
                tf = self.tf_buffer.lookup_transform(self.vio_frame, self.camera_frame, Time.from_msg(msg.header.stamp),
                                                     Duration(seconds=0.1))
                pts = np.concatenate([q for _, q in list(self.points)])
                intr = (self.k[0, 0], self.k[1, 1], self.k[0, 2], self.k[1, 2])
                raw, n = frame_scale(pts, transform_to_matrix(tf), depth, intr)
            except TransformException:
                pass
        if raw is not None:
            self.scale = raw if self.scale is None else (1 - self.smoothing) * self.scale + self.smoothing * raw
        if self.rescale and self.scale is None:
            # 還沒有 VIO 特徵點可校正：DA3（與學到它的學生）原始深度約高估 1.5 倍，寫進地圖會留下錯誤的障礙物，先不發布
            self.status_pub.publish(String(data=json.dumps({"infer_ms": round(infer_ms, 1), "waiting_for_scale": True})))
            return
        scale = self.scale if self.rescale else 1.0
        self.publish_depth(msg, depth * scale)
        status = {"infer_ms": round(infer_ms, 1), "scale": None if self.scale is None else round(float(self.scale), 4),
                  "raw_scale": None if raw is None else round(raw, 4), "points": n}
        self.status_pub.publish(String(data=json.dumps(status)))


def main() -> int:
    rclpy.init()
    node = LiveDepth()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
