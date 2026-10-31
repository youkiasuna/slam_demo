"""依場景清單（generate_world.py 的 .json）產生 OpenVINS 設定目錄。

輸出 estimator_config.yaml、kalibr_imu_chain.yaml、kalibr_imucam_chain.yaml。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from frames import t_imu_camera

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "slam" / "openvins" / "estimator_config.yaml"

# 模擬裡 bias 每次執行固定，random walk 給小的非零值，讓濾波器仍能慢慢修正 bias
GYRO_RANDOM_WALK = 1e-4    # rad/s²/√Hz
ACCEL_RANDOM_WALK = 1e-3   # m/s³/√Hz


def _matrix_yaml(m: np.ndarray, indent: str) -> str:
    return "\n".join(f"{indent}- [{', '.join(f'{v:.9g}' for v in row)}]" for row in m)


def apply_overrides(text: str, overrides: dict[str, str]) -> str:
    """覆蓋 estimator_config.yaml 的頂層參數（key: value）。找不到 key 時報錯，避免打錯字悄悄失效。"""
    lines = text.splitlines()
    for key, value in overrides.items():
        hits = [i for i, line in enumerate(lines) if line.split("#")[0].split(":")[0].strip() == key and ":" in line]
        if not hits:
            raise KeyError(f"estimator_config.yaml 沒有參數 {key}")
        for i in hits:
            lines[i] = f"{key}: {value} # 覆蓋"
    return "\n".join(lines) + "\n"


def _camera_yaml(name: str, t_imu_cam: np.ndarray, overlaps: list[int], cam: dict, topic: str) -> str:
    return f"""{name}:
  T_imu_cam:
{_matrix_yaml(t_imu_cam, "    ")}
  cam_overlaps: {overlaps}
  camera_model: pinhole
  distortion_coeffs: [0.0, 0.0, 0.0, 0.0]
  distortion_model: radtan
  intrinsics: [{cam["fx"]:.6f}, {cam["fy"]:.6f}, {cam["cx"]:.6f}, {cam["cy"]:.6f}]
  resolution: [{cam["width"]}, {cam["height"]}]
  rostopic: {topic}
  timeshift_cam_imu: {float(cam.get("time_offset_s", 0.0)):.6f}
"""


def write_config(manifest: dict, out_dir: Path, image_topic: str = "/camera/image_raw",
                 imu_topic: str = "/imu/data", overrides: dict[str, str] | None = None,
                 accel_scale: tuple[float, float, float] | None = None, stereo: bool = False) -> Path:
    """accel_scale：加速度計各軸的比例（量測 = 比例 × 真實），寫進 kalibr 模型的 Ta，OpenVINS 傳播時用 Ta⁻¹ 修正。
    沒給時用場景清單的 imu.accel_scale（模擬的校正值，見 sim/generate_world.py），舊清單沒有就是 1。
    stereo：加上場景清單裡的右相機（cam1）並開啟雙目追蹤；場景沒有雙目時報錯（更新紀錄 056）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    imu, cam = manifest["imu"], manifest["camera"]
    if accel_scale is None:
        accel_scale = tuple(imu.get("accel_scale", (1.0, 1.0, 1.0)))
    # 實車清單的 openvins_set（car.yaml 調好的參數，更新紀錄 062）當底，命令列 --set / OV_SET 再蓋上去
    base = dict(item.split("=", 1) for item in manifest.get("openvins_set", "").split())
    overrides = {**base, **(overrides or {})} or None
    if stereo:
        if not manifest.get("stereo"):
            raise ValueError("場景清單沒有雙目（generate_world.py --stereo-baseline）")
        overrides = {**(overrides or {}), "use_stereo": "true", "max_cameras": "2"}

    estimator = TEMPLATE.read_text(encoding="utf-8")
    estimator = estimator.replace('filepath_est: "/tmp/ov_estimate.txt"', f'filepath_est: "{out_dir}/ov_estimate.txt"')
    estimator = estimator.replace('filepath_std: "/tmp/ov_estimate_std.txt"', f'filepath_std: "{out_dir}/ov_estimate_std.txt"')
    estimator = estimator.replace('filepath_gt: "/tmp/ov_groundtruth.txt"', f'filepath_gt: "{out_dir}/ov_groundtruth.txt"')
    estimator = estimator.replace('record_timing_filepath: "/tmp/traj_timing.txt"',
                                  f'record_timing_filepath: "{out_dir}/timing.txt"')
    if overrides:
        estimator = apply_overrides(estimator, overrides)
    (out_dir / "estimator_config.yaml").write_text(estimator, encoding="utf-8")

    identity3 = _matrix_yaml(np.eye(3), "    ")
    (out_dir / "kalibr_imu_chain.yaml").write_text(f"""%YAML:1.0

imu0:
  T_i_b:
{_matrix_yaml(np.eye(4), "    ")}
  accelerometer_noise_density: {imu["accel_noise_density"]:.6e}
  accelerometer_random_walk: {imu.get("accel_random_walk", ACCEL_RANDOM_WALK):.6e}
  gyroscope_noise_density: {imu["gyro_noise_density"]:.6e}
  gyroscope_random_walk: {imu.get("gyro_random_walk", GYRO_RANDOM_WALK):.6e}
  rostopic: {imu_topic}
  time_offset: 0.0
  update_rate: {imu["rate_hz"]:.1f}
  model: "kalibr"
  Tw:
{identity3}
  R_IMUtoGYRO:
{identity3}
  Ta:
{_matrix_yaml(np.diag(accel_scale), "    ")}
  R_IMUtoACC:
{identity3}
  Tg:
{_matrix_yaml(np.zeros((3, 3)), "    ")}
""", encoding="utf-8")

    cameras = _camera_yaml("cam0", t_imu_camera(manifest), [1] if stereo else [], cam, image_topic)
    if stereo:
        cameras += "\n" + _camera_yaml("cam1", t_imu_camera(manifest, right=True), [0], cam,
                                       manifest["stereo"]["right_topic"])
    (out_dir / "kalibr_imucam_chain.yaml").write_text("%YAML:1.0\n\n" + cameras, encoding="utf-8")
    return out_dir / "estimator_config.yaml"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--accel-scale", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                        help="加速度計各軸比例（量測 = 比例 × 真實）；預設用場景清單的 imu.accel_scale")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="覆蓋 estimator_config.yaml 的參數，可重複")
    parser.add_argument("--stereo", action="store_true", help="用場景的雙目（cam0 + cam1）")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    overrides = dict(item.split("=", 1) for item in args.set)
    print(write_config(manifest, args.out.resolve(), overrides=overrides,
                       accel_scale=tuple(args.accel_scale) if args.accel_scale else None, stereo=args.stereo))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
