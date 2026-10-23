"""依場景清單（generate_world.py 的 .json）產生 OpenVINS 設定目錄。

輸出 estimator_config.yaml、kalibr_imu_chain.yaml、kalibr_imucam_chain.yaml。
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "slam" / "openvins" / "estimator_config.yaml"

# 模擬裡 bias 每次執行固定，random walk 給小的非零值，讓濾波器仍能慢慢修正 bias
GYRO_RANDOM_WALK = 1e-4    # rad/s²/√Hz
ACCEL_RANDOM_WALK = 1e-3   # m/s³/√Hz


def rot_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def camera_to_imu(manifest: dict) -> np.ndarray:
    """T_imu_cam：相機光學座標 → IMU 座標（IMU 軸向與 base_link 相同）。"""
    # 光學座標：x 右、y 下、z 前；base_link：x 前、y 左、z 上
    r_base_optical = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)
    r = rot_y(math.radians(manifest["camera"]["pitch_deg"])) @ r_base_optical
    p = np.array(manifest["camera_xyz_in_base"]) - np.array(manifest["imu"]["xyz_in_base"])
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = r, p
    return t


def _matrix_yaml(m: np.ndarray, indent: str) -> str:
    return "\n".join(f"{indent}- [{', '.join(f'{v:.9g}' for v in row)}]" for row in m)


def write_config(manifest: dict, out_dir: Path, image_topic: str = "/camera/image_raw",
                 imu_topic: str = "/imu/data") -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    imu, cam = manifest["imu"], manifest["camera"]

    estimator = TEMPLATE.read_text(encoding="utf-8")
    estimator = estimator.replace('filepath_est: "/tmp/ov_estimate.txt"', f'filepath_est: "{out_dir}/ov_estimate.txt"')
    estimator = estimator.replace('filepath_std: "/tmp/ov_estimate_std.txt"', f'filepath_std: "{out_dir}/ov_estimate_std.txt"')
    estimator = estimator.replace('filepath_gt: "/tmp/ov_groundtruth.txt"', f'filepath_gt: "{out_dir}/ov_groundtruth.txt"')
    estimator = estimator.replace('record_timing_filepath: "/tmp/traj_timing.txt"',
                                  f'record_timing_filepath: "{out_dir}/timing.txt"')
    (out_dir / "estimator_config.yaml").write_text(estimator, encoding="utf-8")

    identity3 = _matrix_yaml(np.eye(3), "    ")
    (out_dir / "kalibr_imu_chain.yaml").write_text(f"""%YAML:1.0

imu0:
  T_i_b:
{_matrix_yaml(np.eye(4), "    ")}
  accelerometer_noise_density: {imu["accel_noise_density"]:.6e}
  accelerometer_random_walk: {ACCEL_RANDOM_WALK:.6e}
  gyroscope_noise_density: {imu["gyro_noise_density"]:.6e}
  gyroscope_random_walk: {GYRO_RANDOM_WALK:.6e}
  rostopic: {imu_topic}
  time_offset: 0.0
  update_rate: {imu["rate_hz"]:.1f}
  model: "kalibr"
  Tw:
{identity3}
  R_IMUtoGYRO:
{identity3}
  Ta:
{identity3}
  R_IMUtoACC:
{identity3}
  Tg:
{_matrix_yaml(np.zeros((3, 3)), "    ")}
""", encoding="utf-8")

    (out_dir / "kalibr_imucam_chain.yaml").write_text(f"""%YAML:1.0

cam0:
  T_imu_cam:
{_matrix_yaml(camera_to_imu(manifest), "    ")}
  cam_overlaps: []
  camera_model: pinhole
  distortion_coeffs: [0.0, 0.0, 0.0, 0.0]
  distortion_model: radtan
  intrinsics: [{cam["fx"]:.6f}, {cam["fy"]:.6f}, {cam["cx"]:.6f}, {cam["cy"]:.6f}]
  resolution: [{cam["width"]}, {cam["height"]}]
  rostopic: {image_topic}
""", encoding="utf-8")
    return out_dir / "estimator_config.yaml"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    print(write_config(manifest, args.out.resolve()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
