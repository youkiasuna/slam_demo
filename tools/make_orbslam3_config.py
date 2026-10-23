"""依場景清單產生 ORB-SLAM3（單目 + IMU）的設定檔。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from frames import t_imu_camera
from make_openvins_config import ACCEL_RANDOM_WALK, GYRO_RANDOM_WALK


def write_config(manifest: dict, out: Path, n_features: int = 1000) -> Path:
    cam, imu = manifest["camera"], manifest["imu"]
    t = t_imu_camera(manifest)
    data = ", ".join(f"{v:.9g}" for v in t.flatten())
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"""%YAML:1.0
# 由 tools/make_orbslam3_config.py 依場景清單產生
File.version: "1.0"

Camera.type: "PinHole"
Camera1.fx: {cam["fx"]:.6f}
Camera1.fy: {cam["fy"]:.6f}
Camera1.cx: {cam["cx"]:.6f}
Camera1.cy: {cam["cy"]:.6f}
Camera1.k1: 0.0
Camera1.k2: 0.0
Camera1.p1: 0.0
Camera1.p2: 0.0
Camera.width: {cam["width"]}
Camera.height: {cam["height"]}
Camera.fps: {round(cam["rate_hz"])}
Camera.RGB: 1

# 相機 → IMU（body）
IMU.T_b_c1: !!opencv-matrix
   rows: 4
   cols: 4
   dt: f
   data: [{data}]

IMU.NoiseGyro: {imu["gyro_noise_density"]:.6e}
IMU.NoiseAcc: {imu["accel_noise_density"]:.6e}
IMU.GyroWalk: {GYRO_RANDOM_WALK:.6e}
IMU.AccWalk: {ACCEL_RANDOM_WALK:.6e}
IMU.Frequency: {imu["rate_hz"]:.1f}

ORBextractor.nFeatures: {n_features}
ORBextractor.scaleFactor: 1.2
ORBextractor.nLevels: 8
ORBextractor.iniThFAST: 20
ORBextractor.minThFAST: 7

Viewer.KeyFrameSize: 0.05
Viewer.KeyFrameLineWidth: 1.0
Viewer.GraphLineWidth: 0.9
Viewer.PointSize: 2.0
Viewer.CameraSize: 0.08
Viewer.CameraLineWidth: 3.0
Viewer.ViewpointX: 0.0
Viewer.ViewpointY: -0.7
Viewer.ViewpointZ: -3.5
Viewer.ViewpointF: 500.0
""", encoding="utf-8")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--features", type=int, default=1000)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    print(write_config(manifest, args.out, args.features))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
