"""把錄影轉成 EuRoC 格式，給 ORB-SLAM3 的 mono_inertial_euroc 離線執行。

輸出：
  <out>/mav0/cam0/data/<ns>.png   灰階影像
  <out>/mav0/imu0/data.csv        t[ns], gx, gy, gz, ax, ay, az
  <out>/times.txt                 影像時間戳（ns），一行一個
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from bag_utils import read_messages


def to_ns(msg) -> int:
    return msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec


def image_to_gray(msg) -> np.ndarray:
    data = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    if msg.encoding in ("rgb8", "bgr8"):
        img = data[:, : msg.width * 3].reshape(msg.height, msg.width, 3)
        code = cv2.COLOR_RGB2GRAY if msg.encoding == "rgb8" else cv2.COLOR_BGR2GRAY
        return cv2.cvtColor(img, code)
    if msg.encoding == "mono8":
        return data[:, : msg.width].copy()
    raise ValueError(f"不支援的影像編碼：{msg.encoding}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bag", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--image-topic", default="/camera/image_raw")
    parser.add_argument("--imu-topic", default="/imu/data")
    args = parser.parse_args()

    cam_dir = args.out / "mav0" / "cam0" / "data"
    imu_dir = args.out / "mav0" / "imu0"
    cam_dir.mkdir(parents=True, exist_ok=True)
    imu_dir.mkdir(parents=True, exist_ok=True)
    image_stamps, imu_rows = [], []
    for topic, msg in read_messages(args.bag, [args.image_topic, args.imu_topic]):
        t = to_ns(msg)
        if topic == args.image_topic:
            if image_stamps and t <= image_stamps[-1]:
                continue  # 重複或倒退的時間戳
            cv2.imwrite(str(cam_dir / f"{t}.png"), image_to_gray(msg))
            image_stamps.append(t)
        else:
            w, a = msg.angular_velocity, msg.linear_acceleration
            imu_rows.append((t, w.x, w.y, w.z, a.x, a.y, a.z))
    imu_rows.sort(key=lambda r: r[0])
    with (imu_dir / "data.csv").open("w", encoding="utf-8") as f:
        f.write("#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],"
                "a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]\n")
        for row in imu_rows:
            f.write(f"{row[0]}," + ",".join(f"{v:.9f}" for v in row[1:]) + "\n")
    (args.out / "times.txt").write_text("\n".join(str(t) for t in image_stamps) + "\n", encoding="utf-8")
    print(f"影像 {len(image_stamps)} 張、IMU {len(imu_rows)} 筆 → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
