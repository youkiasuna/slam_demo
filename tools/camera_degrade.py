"""手機相機的影像劣化（更新紀錄 061）：乾淨的模擬影像 → 像手機拍的，再交給 OpenVINS。

模擬的相機是理想的：全域快門、沒有動態模糊、沒有壓縮、時間戳精準。手機實際上：
- 捲簾快門：每一列的曝光時間不同（讀出 readout_s），轉彎時影像歪斜；
- 動態模糊：曝光 exposure_s 內影像移動 ω × 曝光 × fx 像素；
（PHONE 的讀出 25 ms、曝光 20 ms、延遲 30 ms 都是沒有量測依據的設定值，實車錄影後校正，更新紀錄 061）
- 雜訊、JPEG（phone/static/index.html 用 0.85）；
- 時間戳：瀏覽器時間比曝光晚一段固定時間（dt_s，OpenVINS 線上校正）再加抖動（jitter_s）。

模糊與歪斜用 IMU 的角速度算（車子是平面運動：yaw 角速度 → 橫向、pitch → 縱向；相機朝前，和車身 x 軸同向）。
雙目時左右相機用同一組參數，時間戳抖動由影像時間決定（左右同步不受影響）。

  python tools/camera_degrade.py --ros-args -p use_sim_time:=true -p fx:=467.7 -p spec:="phone jpeg=85 noise=0"
  （scripts/run_openvins.sh 的 OV_DEGRADE 會把錄影的影像改名成 *_clean 再由這裡發布原本的話題；
  覆蓋參數用 spec 整串給，不要同一個鍵給兩次 -p，見 parse_spec）
"""

from __future__ import annotations

import sys
import threading
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, Imu

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "depth" / "distill"))
from phone_aug import jpeg, line_kernel  # noqa: E402

PHONE = {"exposure_s": 0.02, "readout_s": 0.025, "jpeg": 85, "noise": 2.5, "dt_s": 0.03, "jitter_s": 0.002}


def parse_spec(spec: str) -> dict[str, float]:
    """OV_DEGRADE / DEGRADE 的字串（"phone noise=2.5 dt_s=0"）→ 要覆蓋的參數；同一個鍵出現多次取最後一個，值一律轉成 float。
    腳本以前每個鍵各給一個 -p：同名參數給兩次、型別不同（先 0 再 2.5）時 ROS 保留第一個，
    061–066 的逐項拆解因此只有 JPEG 生效（更新紀錄 067），所以改成整串交給這裡解析。"""
    out = {}
    for tok in spec.split():
        if tok == "phone":
            continue
        k, sep, v = tok.partition("=")
        if not sep or k not in PHONE:
            raise ValueError(f"劣化參數看不懂：{tok!r}（可用 {', '.join(PHONE)}）")
        out[k] = float(v)
    return out


_GRIDS: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _grids(h: int, w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """remap 的基本座標與每列相對中間列的時間比例（每種解析度算一次；每張重建要 10 ms）。"""
    if (h, w) not in _GRIDS:
        xs = np.tile(np.arange(w, dtype=np.float32), (h, 1))
        ys = np.repeat(np.arange(h, dtype=np.float32)[:, None], w, axis=1)
        _GRIDS[(h, w)] = (xs, ys, (np.arange(h, dtype=np.float32) / h - 0.5)[:, None])
    return _GRIDS[(h, w)]


def degrade(img: np.ndarray, wz: float, wy: float, fx: float, fy: float, p: dict, rng: np.random.Generator) -> np.ndarray:
    """img（H×W×3 uint8）在角速度 wz（yaw）、wy（pitch，rad/s）下的手機影像。
    車子左轉（wz > 0）時景物在影像中往右移（+u），所以晚曝光的列內容往右偏。"""
    h, w = img.shape[:2]
    out = img
    # 捲簾快門：第 r 列比中間那列晚 (r/H − 0.5)·readout 曝光，這段時間影像橫移 fx·wz·dt、縱移 fy·wy·dt
    if p["readout_s"] > 0 and (abs(wz) + abs(wy)) > 1e-3:
        xs, ys, frac = _grids(h, w)
        out = cv2.remap(out, xs - frac * (fx * wz * p["readout_s"]), ys - frac * (fy * wy * p["readout_s"]),
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # 動態模糊：曝光時間內的位移
    du, dv = fx * wz * p["exposure_s"], fy * wy * p["exposure_s"]
    length = float(np.hypot(du, dv))
    if length > 0.7:
        size = (int(np.ceil(length)) | 1) + 2
        out = cv2.filter2D(out, -1, line_kernel(length, float(np.arctan2(dv, du)), size), borderType=cv2.BORDER_REFLECT)
    if p["noise"] > 0:
        # cv2.randn（每張用 rng 給種子，重播結果固定）比 numpy 亂數快 3 倍（11.6 → 3.8 ms），整數雜訊加在 uint8 上、飽和截斷（更新紀錄 065）
        cv2.setRNGSeed(int(rng.integers(0, 2**31 - 1)))
        n = np.empty((out.shape[0], out.size // out.shape[0]), np.int16)   # 攤平成單通道：多通道時 randn 只給第一個通道雜訊
        cv2.randn(n, 0, float(p["noise"]))
        out = cv2.add(out, n.reshape(out.shape), dtype=cv2.CV_8U)
    return jpeg(out, int(p["jpeg"])) if p["jpeg"] > 0 else out


class CameraDegrade(Node):
    def __init__(self) -> None:
        super().__init__("camera_degrade")
        # dynamic_typing：命令列給 exposure_s:=0 會被當成整數，不放寬型別時節點直接當掉
        loose = ParameterDescriptor(dynamic_typing=True)
        self.p = {k: float(self.declare_parameter(k, v, loose).value) for k, v in PHONE.items()}
        self.p.update(parse_spec(str(self.declare_parameter("spec", "", loose).value)))   # 腳本用這個（更新紀錄 067）
        self.fx = float(self.declare_parameter("fx", 467.74, loose).value)
        self.gyro: deque[tuple[float, float, float]] = deque(maxlen=400)
        reliable = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)   # OpenVINS 用 reliable 訂閱
        self.create_subscription(Imu, "/imu/data", self.on_imu, QoSProfile(depth=400, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.pubs = {}
        # 劣化丟給 2 條執行緒（OpenCV 運算會放開 GIL），回呼馬上返回：雙目 20 Hz 時單執行緒每對要 47 ms、模擬一忙就掉幀。
        # rclpy 的 MultiThreadedExecutor 開銷太大（IMU 200 Hz 一起排程，4 分鐘只處理 320 張），所以不用它（更新紀錄 065）
        self.pool = ThreadPoolExecutor(max_workers=int(self.declare_parameter("workers", 2, loose).value))
        for cam in ("/camera", "/camera_right"):
            self.pubs[cam] = self.create_publisher(Image, f"{cam}/image_raw", reliable)
            # reliable：錄影（056 起）與 Gazebo bridge 的影像都是 reliable；best effort 在主機忙時會丟大張影像（傍晚那批丟了 13–41%，更新紀錄 065）
            self.create_subscription(Image, f"{cam}/image_clean", lambda m, c=cam: self.pool.submit(self.process, m, c), reliable)
        self.count = 0
        self.lock = threading.Lock()
        self.rate_cache: dict[int, tuple[float, float]] = {}
        self.create_timer(30.0, lambda: self.get_logger().info(f"已劣化 {self.count} 張"))   # 被中途結束時也查得到張數
        self.get_logger().info(f"手機相機劣化：{self.p}，fx {self.fx:.1f}")

    def on_imu(self, msg: Imu) -> None:
        t = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        self.gyro.append((t, msg.angular_velocity.z, msg.angular_velocity.y))

    def rates(self, ns: int) -> tuple[float, float]:
        """曝光時間內的平均角速度（IMU 和車身同向）。只用影像時間之前的 IMU（重播時一定已經收到，結果固定），
        同一個時間戳的左右影像共用同一組（各自算時拿到的 IMU 不同，左右的捲簾 / 模糊不一致，雙目尺度會錯，更新紀錄 065）。"""
        with self.lock:
            if ns in self.rate_cache:
                return self.rate_cache[ns]
        t = ns * 1e-9
        span = max(self.p["exposure_s"], 0.01)
        gyro = list(self.gyro)    # IMU 回呼會同時 append，先複製一份
        near = [(z, y) for ti, z, y in gyro if t - span <= ti <= t]
        if not near:
            before = [g for g in gyro if g[0] <= t]
            near = [before[-1][1:]] if before else [(0.0, 0.0)]
        a = np.mean(near, axis=0)
        out = (float(a[0]), float(a[1]))
        with self.lock:
            self.rate_cache[ns] = out
            if len(self.rate_cache) > 200:
                for k in sorted(self.rate_cache)[:100]:
                    del self.rate_cache[k]
        return out

    def process(self, msg: Image, cam: str) -> None:
        try:
            self.on_image(msg, cam)
        except Exception as exc:   # 工作執行緒的例外不會自己印出來
            self.get_logger().error(f"劣化失敗：{exc!r}")

    def on_image(self, msg: Image, cam: str) -> None:
        ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        rng = np.random.default_rng(zlib.crc32(ns.to_bytes(8, "little")))     # 左右同一張影像時間 → 同一組抖動
        wz, wy = self.rates(ns)
        ch = 3 if msg.encoding in ("rgb8", "bgr8") else 1
        img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, ch)
        if ch == 1:
            img = np.repeat(img, 3, axis=2)
        out = degrade(img, wz, wy, self.fx, self.fx, self.p, rng)
        if ch == 1:
            out = out[:, :, :1]
        offset = self.p["dt_s"] + (rng.normal(0, self.p["jitter_s"]) if self.p["jitter_s"] > 0 else 0.0)
        stamp_ns = ns + int(round(1e9 * offset))
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(stamp_ns, 1_000_000_000)
        msg.data = np.ascontiguousarray(out).tobytes()
        self.pubs[cam].publish(msg)
        with self.lock:
            self.count += 1


def main() -> int:
    rclpy.init()
    node = CameraDegrade()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    node.get_logger().info(f"劣化 {node.count} 張")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
