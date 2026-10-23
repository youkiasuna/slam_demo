"""用 VIO 的稀疏 3D 特徵點校正單目深度的尺度。

OpenVINS 追蹤的特徵點有公尺尺度（points_slam、points_msckf，global 座標）。對每張預測深度：
  1. 取時間最接近的特徵點與 SLAM 位姿，把特徵點投影到相機
  2. 比對特徵點深度 z 與預測深度 d：scale = median(z / d)
  3. 特徵點太少時沿用前一張的 scale；scale 做指數平滑避免跳動
輸出校正後的 <ns>.npy 與每張的 scale 統計。
"""

from __future__ import annotations

import argparse
import bisect
import json
import sys
from pathlib import Path

import numpy as np
from sensor_msgs_py import point_cloud2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bag_utils import read_messages, stamp_s  # noqa: E402
from frames import t_imu_camera  # noqa: E402
from nav.slam_tf_bridge import quat_to_matrix, se3  # noqa: E402


def load_slam(bag: Path):
    poses_t, poses = [], []
    clouds_t, clouds = [], []
    pending: dict[float, list[np.ndarray]] = {}
    for topic, msg in read_messages(bag, ["/ov_msckf/poseimu", "/ov_msckf/points_slam", "/ov_msckf/points_msckf"]):
        t = stamp_s(msg)
        if topic == "/ov_msckf/poseimu":
            p, q = msg.pose.pose.position, msg.pose.pose.orientation
            poses_t.append(t)
            poses.append(se3(quat_to_matrix(q), (p.x, p.y, p.z)))
        else:
            pts = point_cloud2.read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True)
            pending.setdefault(t, []).append(np.asarray(pts, dtype=np.float64).reshape(-1, 3))
    for t in sorted(pending):
        clouds_t.append(t)
        clouds.append(np.concatenate(pending[t]))
    return poses_t, poses, clouds_t, clouds


def nearest(times: list[float], t: float) -> int | None:
    k = bisect.bisect_left(times, t)
    cands = [i for i in (k - 1, k) if 0 <= i < len(times)]
    return min(cands, key=lambda i: abs(times[i] - t)) if cands else None


def frame_scale(points_g, t_global_cam, depth, intr, max_depth=6.0):
    """回傳 (z / d 的中位數, 使用的點數)；點不夠時回傳 (None, n)。"""
    fx, fy, cx, cy = intr
    t_cam_global = np.linalg.inv(t_global_cam)
    pc = points_g @ t_cam_global[:3, :3].T + t_cam_global[:3, 3]
    pc = pc[(pc[:, 2] > 0.2) & (pc[:, 2] < max_depth)]
    u = np.round(fx * pc[:, 0] / pc[:, 2] + cx).astype(int)
    v = np.round(fy * pc[:, 1] / pc[:, 2] + cy).astype(int)
    h, w = depth.shape
    ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    z, d = pc[ok, 2], depth[v[ok], u[ok]]
    good = d > 0.1
    ratio = z[good] / d[good]
    return (float(np.median(ratio)), int(len(ratio))) if len(ratio) >= 15 else (None, int(len(ratio)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--slam-bag", type=Path, required=True, help="run_openvins.sh 錄的 slam_bag")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smooth", type=float, default=0.3, help="scale 指數平滑的新值權重")
    parser.add_argument("--max-gap-s", type=float, default=0.1)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    cam = manifest["camera"]
    intr = (cam["fx"], cam["fy"], cam["cx"], cam["cy"])
    t_ic = t_imu_camera(manifest)
    poses_t, poses, clouds_t, clouds = load_slam(args.slam_bag)
    args.out.mkdir(parents=True, exist_ok=True)
    scale, per_frame = None, []
    for path in sorted(args.pred_dir.glob("*.npy"), key=lambda q: int(q.stem)):
        t = int(path.stem) * 1e-9
        depth = np.load(path).astype(np.float32)
        i, j = nearest(poses_t, t), nearest(clouds_t, t)
        raw, n = None, 0
        if i is not None and j is not None and abs(poses_t[i] - t) < args.max_gap_s and abs(clouds_t[j] - t) < args.max_gap_s:
            raw, n = frame_scale(clouds[j], poses[i] @ t_ic, depth, intr)
        if raw is not None:
            scale = raw if scale is None else (1 - args.smooth) * scale + args.smooth * raw
        per_frame.append({"t": t, "raw_scale": raw, "points": n, "scale": scale})
        if scale is not None:
            np.save(args.out / path.name, (depth * scale).astype(np.float16))
    used = [f["raw_scale"] for f in per_frame if f["raw_scale"] is not None]
    summary = {"frames": len(per_frame), "frames_with_scale": len(used),
               "scale_median": float(np.median(used)) if used else None,
               "scale_p10_p90": [float(np.percentile(used, 10)), float(np.percentile(used, 90))] if used else None,
               "points_median": float(np.median([f["points"] for f in per_frame])) if per_frame else 0}
    (args.out / "rescale_summary.json").write_text(json.dumps({"summary": summary, "frames": per_frame}, indent=1) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
