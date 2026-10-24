"""從錄影離線建 occupancy grid，並和真值地圖比較。

位姿來源：
  truth  Gazebo 真值（上限基準）
  slam   SLAM 輸出的 TUM 軌跡；用開頭一段做 4 自由度對齊到 Gazebo 座標（等同實際使用時已知出發點），
         之後的漂移會如實反映在地圖上
深度來源：
  預設   錄影中的 /sim/depth（Gazebo 真值深度，上限基準）
  --depth-dir  單目深度模型預測的 <ns>.npy（depth/predict_depth_da3.py 的輸出）
"""

from __future__ import annotations

import argparse
import bisect
import dataclasses
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from evo.core import sync
from evo.tools import file_interface

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bag_utils import read_messages, stamp_s  # noqa: E402
from eval_slam import align_posyaw, to_base_frame  # noqa: E402
from frames import t_base_camera, t_base_sensor  # noqa: E402
from mapping.evaluate import evaluate  # noqa: E402
from mapping.gt_map import gt_grid  # noqa: E402
from mapping.occupancy import FREE, OCCUPIED, GridSpec, MapperParams, OccupancyMapper  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROBOT_RADIUS_M = 0.2


def load_poses(run: Path, source: str, est: Path | None, sensor: str, head_align_s: float, manifest: dict):
    truth = file_interface.read_tum_trajectory_file(str(run / "truth.tum"))
    if source == "truth":
        return truth.timestamps, truth.poses_se3, None
    traj = to_base_frame(file_interface.read_tum_trajectory_file(str(est)), t_base_sensor(manifest, sensor))
    ref, est_sync = sync.associate_trajectories(truth, traj, max_diff=0.02)
    head = ref.timestamps <= ref.timestamps[0] + head_align_s
    r, t = align_posyaw(est_sync.positions_xyz[head], ref.positions_xyz[head])
    align = np.eye(4)
    align[:3, :3], align[:3, 3] = r, t
    return traj.timestamps, [align @ p for p in traj.poses_se3], {"yaw_deg": float(np.degrees(np.arctan2(r[1, 0], r[0, 0]))),
                                                                   "translation": t.tolist()}


def depth_image(msg) -> np.ndarray:
    if msg.encoding != "32FC1":
        raise ValueError(f"深度影像編碼應為 32FC1，收到 {msg.encoding}")
    return np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.step // 4)[:, : msg.width]


def depth_frames(bag: Path, depth_dir: Path | None):
    """依時間順序產生 (時間, 深度影像)。"""
    if depth_dir is None:
        for _, msg in read_messages(bag, ["/sim/depth"]):
            yield stamp_s(msg), depth_image(msg)
        return
    for path in sorted(depth_dir.glob("*.npy"), key=lambda q: int(q.stem)):
        yield int(path.stem) * 1e-9, np.load(path).astype(np.float32)


def plot(path: Path, pred: np.ndarray, gt: np.ndarray, spec: GridSpec, poses_xy: np.ndarray, title: str) -> None:
    rgb = np.full(pred.shape + (3,), 0.55)               # 灰：unknown
    rgb[pred == FREE] = (1.0, 1.0, 1.0)
    rgb[pred == OCCUPIED] = (0.1, 0.1, 0.1)
    gt_occ_only = (gt == OCCUPIED) & (pred != OCCUPIED)
    rgb[gt_occ_only] = rgb[gt_occ_only] * 0.4 + np.array([0.85, 0.2, 0.2]) * 0.6   # 紅：真值是障礙但沒標到
    false_free = (pred == FREE) & (gt == OCCUPIED)
    rgb[false_free] = (1.0, 0.6, 0.0)                     # 橘：誤標為可通行（危險）
    extent = (spec.origin_xy[0], spec.origin_xy[0] + spec.size_xy[0] * spec.resolution,
              spec.origin_xy[1], spec.origin_xy[1] + spec.size_xy[1] * spec.resolution)
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.imshow(rgb, origin="lower", extent=extent, interpolation="nearest")
    ax.plot(poses_xy[:, 0], poses_xy[:, 1], color="#2e86ab", lw=1, label="pose used for mapping")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--pose", choices=("truth", "slam"), required=True)
    parser.add_argument("--est", type=Path, default=None, help="--pose slam 時的 TUM 軌跡")
    parser.add_argument("--sensor", choices=("base", "imu", "camera"), default="imu")
    parser.add_argument("--head-align-s", type=float, default=15.0)
    parser.add_argument("--max-pose-gap-s", type=float, default=0.03)
    parser.add_argument("--pixel-stride", type=int, default=8)
    parser.add_argument("--depth-dir", type=Path, default=None, help="改用預測深度（<ns>.npy）")
    parser.add_argument("--mapper", action="append", default=[], metavar="KEY=VALUE",
                        help="覆蓋 MapperParams 的欄位（可重複），例如 --mapper hit_logodds=0.4 --mapper max_range=3")
    parser.add_argument("--label", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.pose == "slam" and args.est is None:
        parser.error("--pose slam 需要 --est")

    manifest = json.loads((args.run / "world.json").read_text(encoding="utf-8"))
    cam = manifest["camera"]
    intrinsics = (cam["fx"], cam["fy"], cam["cx"], cam["cy"])
    times, poses, alignment = load_poses(args.run, args.pose, args.est, args.sensor, args.head_align_s, manifest)
    times = list(times)
    t_bc = t_base_camera(manifest)
    spec = GridSpec()
    overrides = {k: float(v) for k, v in (item.split("=", 1) for item in args.mapper)}
    mapper = OccupancyMapper(spec, dataclasses.replace(MapperParams(pixel_stride=args.pixel_stride), **overrides))
    used, skipped, used_xy = 0, 0, []
    for t, depth in depth_frames(args.run / "bag", args.depth_dir):
        k = bisect.bisect_left(times, t)
        best = min((i for i in (k - 1, k) if 0 <= i < len(times)), key=lambda i: abs(times[i] - t), default=None)
        if best is None or abs(times[best] - t) > args.max_pose_gap_s:
            skipped += 1
            continue
        t_wb = poses[best]
        mapper.integrate(depth, intrinsics, t_wb @ t_bc)
        mapper.mark_free_disk(tuple(t_wb[:2, 3]), ROBOT_RADIUS_M)
        used_xy.append(t_wb[:2, 3])
        used += 1
    pred = mapper.grid()
    gt = gt_grid(manifest, spec)
    report = {"label": args.label, "pose": args.pose, "est": str(args.est) if args.est else None,
              "depth": str(args.depth_dir) if args.depth_dir else "gazebo_truth",
              "mapper_overrides": overrides, "depth_frames_used": used, "depth_frames_skipped": skipped, "alignment": alignment,
              **evaluate(pred, gt)}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.out_dir / f"grid_{args.label}.npy", pred)
    (args.out_dir / f"map_{args.label}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                                          encoding="utf-8")
    plot(args.out_dir / f"map_{args.label}.png", pred, gt, spec, np.array(used_xy) if used_xy else np.zeros((0, 2)),
         f"{args.label}: IoU {report['occ_iou']:.2f}, known {report['known_ratio']:.2f}, "
         f"false-free {report['false_free_rate']:.3f}")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
