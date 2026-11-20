"""實車清單：hw/car.yaml（量測）+ 相機校正 → car.json（和模擬的 world.json 同樣的欄位）與 car.urdf（更新紀錄 060）。

下游照模擬的流程用：tools/make_openvins_config.py --manifest car.json、slam_tf_bridge 的 imu_xyz_in_base / start_xy_yaw、
robot_state_publisher 的 URDF。相機內參是 phone_bridge 去畸變後的（phone/camera_model.py），所以 OpenVINS 畸變給 0。
實車沒有地圖座標的先驗：出發點就是 map 原點（start_xy_yaw = 0）。

  pixi run python hw/make_car_manifest.py [--car hw/car.yaml] [--out outputs/car]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "phone"))
from camera_model import CameraModel  # noqa: E402


def build_manifest(car: dict, root: Path = ROOT) -> dict:
    cam, imu = car["camera"], car["imu"]
    calib_path = root / cam["calibration"]
    calib = yaml.safe_load(calib_path.read_text(encoding="utf-8")) if calib_path.exists() else {}
    model = CameraModel(calib or {}, int(cam["width"]), int(cam["height"]))
    fx, fy, cx, cy = model.intrinsics
    rpy = [float(v) for v in cam.get("rpy_in_base_deg", [0.0, 0.0, 0.0])]
    return {
        "real": True,
        "camera_calibrated": model.calibrated,
        "start_xy_yaw": [0.0, 0.0, 0.0],
        "camera": {"width": int(cam["width"]), "height": int(cam["height"]), "rate_hz": float(cam["rate_hz"]),
                   "fx": fx, "fy": fy, "cx": cx, "cy": cy,
                   "horizontal_fov_rad": 2 * math.atan(cam["width"] / 2 / fx),
                   "pitch_deg": rpy[1], "rpy_in_base_deg": rpy, "time_offset_s": float(cam.get("time_offset_s", 0.0))},
        "camera_xyz_in_base": [float(v) for v in cam["xyz_in_base"]],
        "imu": {"xyz_in_base": [float(v) for v in imu["xyz_in_base"]], "rate_hz": float(imu["rate_hz"]),
                # 晶片安裝角度：esp32_bridge 發布前已轉回車身方向，所以 URDF 的 imu_joint 仍是 rpy 0（072）
                "rpy_in_base_deg": [float(v) for v in imu.get("rpy_in_base_deg", [0.0, 0.0, 0.0])],
                "gyro_noise_density": float(imu["gyro_noise_density"]),
                "accel_noise_density": float(imu["accel_noise_density"]),
                "gyro_random_walk": float(imu["gyro_random_walk"]),
                "accel_random_walk": float(imu["accel_random_walk"]),
                "accel_scale": [1.0, 1.0, 1.0], "axes": imu.get("axes", "x,y,z")},
        "base_height": float(car["base_height"]),
        "track_width": float(car["track_width"]),
        "wheel_radius": float(car["wheel_radius"]),
        "footprint": car.get("footprint"),
        "esp32": car.get("esp32", {}),
        "encoder": car.get("encoder", {"enabled": False}),
        "openvins_set": car.get("openvins_set") or "",
    }


def urdf(manifest: dict) -> str:
    """base_link → camera_link → camera_optical_frame、base_link → imu_link（和 sim/generate_world.py 的車模同樣的連結名稱）。"""
    r, p, y = (math.radians(v) for v in manifest["camera"]["rpy_in_base_deg"])
    fmt = lambda v: " ".join(f"{x:.6g}" for x in v)
    joints = [
        ("camera_joint", "base_link", "camera_link", manifest["camera_xyz_in_base"], (r, p, y)),
        ("camera_optical_joint", "camera_link", "camera_optical_frame", (0, 0, 0), (-math.pi / 2, 0, -math.pi / 2)),
        ("imu_joint", "base_link", "imu_link", manifest["imu"]["xyz_in_base"], (0, 0, 0)),
    ]
    body = "\n".join(f'  <link name="{n}"/>' for n in ("base_link", "camera_link", "camera_optical_frame", "imu_link"))
    for name, parent, child, xyz, rpy in joints:
        body += (f'\n  <joint name="{name}" type="fixed"><parent link="{parent}"/><child link="{child}"/>'
                 f'<origin xyz="{fmt(xyz)}" rpy="{fmt(rpy)}"/></joint>')
    return f'<?xml version="1.0"?>\n<robot name="slam_demo_car">\n{body}\n</robot>\n'


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--car", type=Path, default=ROOT / "hw" / "car.yaml")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "car")
    args = parser.parse_args()
    manifest = build_manifest(yaml.safe_load(args.car.read_text(encoding="utf-8")))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "car.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.out / "car.urdf").write_text(urdf(manifest), encoding="utf-8")
    cam = manifest["camera"]
    print(f"{args.out / 'car.json'}：相機 {'已校正' if manifest['camera_calibrated'] else '未校正（用視角估計，先做 docs/HARDWARE.md 第 3 步）'}，"
          f"fx {cam['fx']:.1f}、水平視角 {math.degrees(cam['horizontal_fov_rad']):.0f}°；編碼器 {'開' if manifest['encoder'].get('enabled') else '關'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
