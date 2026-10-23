"""用 VIO 的稀疏 3D 特徵點校正單目深度的尺度。

OpenVINS 追蹤的特徵點有公尺尺度（points_slam、points_msckf，global 座標）。對每張預測深度：
  1. 取時間最接近的特徵點與 SLAM 位姿，把特徵點投影到相機
  2. 比對特徵點深度 z 與預測深度 d：scale = median(z / d)
  3. 特徵點太少時沿用前一張的 scale；scale 做指數平滑避免跳動
輸出校正後的 <ns>.npy 與每張的 scale 統計。

--mode inverse_affine：給相對反深度模型（例如 Depth Anything V2）用，擬合 1/z = a·視差 + b，
兩個參數各自做指數平滑。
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


def window_points(clouds_t: list[float], clouds: list[np.ndarray], t: float, window_s: float) -> np.ndarray | None:
    """時間在 [t − window_s, t] 的點雲合併。VIO 3D 點是 global 座標下的靜止世界點，累積多筆可以讓
    投影進畫面的點數多很多；window_s = 0 時只用最接近 t 的一筆（舊行為由呼叫端處理）。"""
    lo, hi = bisect.bisect_left(clouds_t, t - window_s), bisect.bisect_right(clouds_t, t)
    return np.concatenate(clouds[lo:hi]) if hi > lo else None


def nearest(times: list[float], t: float) -> int | None:
    k = bisect.bisect_left(times, t)
    cands = [i for i in (k - 1, k) if 0 <= i < len(times)]
    return min(cands, key=lambda i: abs(times[i] - t)) if cands else None


def project_points(points_g, t_global_cam, image, intr, max_depth=6.0):
    """特徵點投影到影像：回傳 (特徵點深度 z, 該像素的模型輸出值)。"""
    fx, fy, cx, cy = intr
    t_cam_global = np.linalg.inv(t_global_cam)
    pc = points_g @ t_cam_global[:3, :3].T + t_cam_global[:3, 3]
    pc = pc[(pc[:, 2] > 0.2) & (pc[:, 2] < max_depth)]
    u = np.round(fx * pc[:, 0] / pc[:, 2] + cx).astype(int)
    v = np.round(fy * pc[:, 1] / pc[:, 2] + cy).astype(int)
    h, w = image.shape
    ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return pc[ok, 2], image[v[ok], u[ok]].astype(np.float64)


def frame_inverse_affine(points_g, t_global_cam, disparity, intr, min_points=15):
    """擬合 1/z = a·disp + b（最小平方，依殘差剔除離群點後重擬）。回傳 ((a, b), 點數) 或 (None, 點數)。
    特徵點的深度需要有一定範圍，否則兩個參數無法分開。"""
    z, disp = project_points(points_g, t_global_cam, disparity, intr)
    if len(z) < min_points:
        return None, int(len(z))
    inv = 1.0 / z
    if np.ptp(disp) < 1e-6:
        return None, int(len(z))            # 所有點的視差一樣，兩個參數無法分開
    a, b = np.polyfit(disp, inv, 1)
    resid = np.abs(inv - (a * disp + b))
    keep = resid <= 3 * (np.median(resid) + 1e-9)   # 依殘差剔除離群點後再擬合一次
    if keep.sum() < min_points:
        return None, int(keep.sum())
    a, b = np.polyfit(disp[keep], inv[keep], 1)
    if a <= 0:
        return None, int(keep.sum())
    return (float(a), float(b)), int(keep.sum())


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
    parser.add_argument("--window-s", type=float, default=0.0, help="累積這麼多秒內的 VIO 點雲一起擬合（0：只用最接近的一筆）")
    parser.add_argument("--mode", choices=("scale", "inverse_affine"), default="scale",
                        help="scale：公尺深度模型（DA3）；inverse_affine：相對反深度模型（DA-V2）")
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
        pts = window_points(clouds_t, clouds, t, args.window_s) if args.window_s > 0 else (
            clouds[j] if j is not None and abs(clouds_t[j] - t) < args.max_gap_s else None)
        if i is not None and pts is not None and abs(poses_t[i] - t) < args.max_gap_s:
            fit = frame_scale if args.mode == "scale" else frame_inverse_affine
            raw, n = fit(pts, poses[i] @ t_ic, depth, intr)
        if raw is not None:
            raw_arr = np.atleast_1d(np.asarray(raw, dtype=np.float64))
            scale = raw_arr if scale is None else (1 - args.smooth) * scale + args.smooth * raw_arr
        per_frame.append({"t": t, "raw_scale": None if raw is None else np.atleast_1d(raw).tolist(), "points": n,
                          "scale": None if scale is None else scale.tolist()})
        if scale is None:
            continue
        if args.mode == "scale":
            out = depth * scale[0]
        else:
            inv = scale[0] * depth + scale[1]
            out = np.where(inv > 1.0 / 30.0, 1.0 / np.maximum(inv, 1e-6), 0.0)   # 超過 30 m 或無效 → 0
        np.save(args.out / path.name, out.astype(np.float16))
    used = [f["raw_scale"][0] for f in per_frame if f["raw_scale"] is not None]
    summary = {"mode": args.mode, "frames": len(per_frame), "frames_with_scale": len(used),
               "scale_median": float(np.median(used)) if used else None,
               "scale_p10_p90": [float(np.percentile(used, 10)), float(np.percentile(used, 90))] if used else None,
               "points_median": float(np.median([f["points"] for f in per_frame])) if per_frame else 0}
    (args.out / "rescale_summary.json").write_text(json.dumps({"summary": summary, "frames": per_frame}, indent=1) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
