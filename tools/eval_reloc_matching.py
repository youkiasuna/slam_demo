"""重新定位的特徵匹配比較：ORB vs DISK + LightGlue（GPU）。在 pixi depth 環境執行。

資料：帶深度的錄影（frames_depth 影格、校正後的單目深度、真值軌跡）。
第一圈的影格當關鍵幀、第二圈當查詢；用真值找位置相近的配對（距離 < 0.6 m、朝向差 < 30°），
各自做匹配 → 關鍵幀深度得到 3D 點 → PnP，和真值比較。

輸出：成功率（位置誤差 < 0.2 m 且角度誤差 < 5°）、內點數、每次耗時。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from frames import t_base_camera  # noqa: E402


def quat_to_matrix(qx, qy, qz, qw):
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])


def load_camera_poses(truth_tum: Path, manifest: dict):
    data = np.loadtxt(truth_tum)
    t_bc = t_base_camera(manifest)
    poses = []
    for row in data:
        t_wb = np.eye(4)
        t_wb[:3, :3] = quat_to_matrix(*row[4:8])
        t_wb[:3, 3] = row[1:4]
        poses.append(t_wb @ t_bc)
    return data[:, 0], poses


def pose_error(t_est: np.ndarray, t_true: np.ndarray) -> tuple[float, float]:
    d = np.linalg.inv(t_true) @ t_est
    ang = math.degrees(math.acos(np.clip((np.trace(d[:3, :3]) - 1) / 2, -1, 1)))
    return float(np.linalg.norm(d[:3, 3])), ang


def pnp(obj, img, k):
    if len(obj) < 15:
        return None, 0
    ok, rvec, tvec, inl = cv2.solvePnPRansac(np.asarray(obj, np.float64), np.asarray(img, np.float64), k, None,
                                             reprojectionError=3.0, iterationsCount=300, confidence=0.99,
                                             flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl) < 15:
        return None, 0 if inl is None else len(inl)
    idx = inl[:, 0]
    rvec, tvec = cv2.solvePnPRefineLM(np.asarray(obj)[idx], np.asarray(img)[idx], k, None, rvec, tvec)
    r, _ = cv2.Rodrigues(rvec)
    t_cw = np.eye(4)
    t_cw[:3, :3], t_cw[:3, 3] = r, tvec[:, 0]
    return np.linalg.inv(t_cw), len(idx)


def backproject(uv, depth, k, t_wc):
    u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    h, w = depth.shape
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    z = np.zeros(len(uv))
    z[inside] = depth[v[inside], u[inside]]
    ok = (z > 0.2) & (z < 6.0)
    rays = (np.linalg.inv(k) @ np.vstack([uv.T, np.ones(len(uv))])).T
    pts = (rays * z[:, None]) @ t_wc[:3, :3].T + t_wc[:3, 3]
    return pts, ok


class OrbMatcher:
    name = "orb"

    def __init__(self):
        self.orb = cv2.ORB_create(nfeatures=1000, fastThreshold=12)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)

    def features(self, gray):
        kps, desc = self.orb.detectAndCompute(gray, None)
        return np.array([k.pt for k in kps]) if kps else np.zeros((0, 2)), desc

    def match(self, fa, fb):
        if fa[1] is None or fb[1] is None:
            return np.zeros((0, 2), int)
        pairs = [p for p in self.bf.knnMatch(fa[1], fb[1], k=2) if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
        return np.array([(p[0].queryIdx, p[0].trainIdx) for p in pairs], int).reshape(-1, 2)


class LightGlueMatcher:
    name = "disk_lightglue"

    def __init__(self, max_kp=1024):
        import kornia.feature as KF
        import torch
        self.torch = torch
        self.disk = KF.DISK.from_pretrained("depth").cuda().eval()
        self.lg = KF.LightGlueMatcher("disk").cuda().eval()
        self.max_kp = max_kp

    def features(self, gray):
        torch = self.torch
        img = torch.from_numpy(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)).permute(2, 0, 1).float().cuda()[None] / 255
        with torch.inference_mode():
            f = self.disk(img, self.max_kp, pad_if_not_divisible=True)[0]
        return f.keypoints, f.descriptors, gray.shape

    def match(self, fa, fb):
        import kornia.feature as KF
        torch = self.torch
        with torch.inference_mode():
            lafa = KF.laf_from_center_scale_ori(fa[0][None], torch.ones(1, len(fa[0]), 1, 1, device="cuda"))
            lafb = KF.laf_from_center_scale_ori(fb[0][None], torch.ones(1, len(fb[0]), 1, 1, device="cuda"))
            _, idx = self.lg(fa[1], fb[1], lafa, lafb, hw1=torch.tensor(fa[2], device="cuda"),
                             hw2=torch.tensor(fb[2], device="cuda"))
        return idx.cpu().numpy().reshape(-1, 2)

    @staticmethod
    def points(f):
        return f[0].cpu().numpy()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--depth-dir", type=Path, required=True, help="關鍵幀用的深度（<ns>.npy）")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-pairs", type=int, default=200)
    args = parser.parse_args()
    manifest = json.loads((args.run / "world.json").read_text(encoding="utf-8"))
    cam = manifest["camera"]
    k = np.array([[cam["fx"], 0, cam["cx"]], [0, cam["fy"], cam["cy"]], [0, 0, 1]])
    times, poses = load_camera_poses(args.run / "truth.tum", manifest)
    frames = sorted((args.run / "frames_depth").glob("*.png"), key=lambda p: int(p.stem))
    stamps = np.array([int(p.stem) * 1e-9 for p in frames])
    idx_pose = np.clip(np.searchsorted(times, stamps), 0, len(times) - 1)
    cam_poses = [poses[i] for i in idx_pose]
    half = stamps[0] + (stamps[-1] - stamps[0]) / 2
    keys = [i for i in range(len(frames)) if stamps[i] < half and (args.depth_dir / f"{frames[i].stem}.npy").exists()]
    queries = [i for i in range(len(frames)) if stamps[i] >= half]
    pairs = []
    for q in queries:
        best, best_d = None, 0.6
        for kf in keys:
            d = np.linalg.norm(cam_poses[q][:2, 3] - cam_poses[kf][:2, 3])
            if d < best_d and float(cam_poses[q][:3, 2] @ cam_poses[kf][:3, 2]) > math.cos(math.radians(30)):
                best, best_d = kf, d
        if best is not None:
            pairs.append((q, best))
    pairs = pairs[:: max(1, len(pairs) // args.max_pairs)][: args.max_pairs]
    report = {"pairs": len(pairs)}
    for matcher in (OrbMatcher(), LightGlueMatcher()):
        ok_count, inliers, times_ms, errs = 0, [], [], []
        cache = {}
        for q, kf in pairs:
            t0 = time.perf_counter()
            for i in (q, kf):
                if i not in cache:
                    cache[i] = matcher.features(cv2.imread(str(frames[i]), cv2.IMREAD_GRAYSCALE))
            m = matcher.match(cache[q], cache[kf])
            uv_q = cache[q][0] if matcher.name == "orb" else LightGlueMatcher.points(cache[q])
            uv_k = cache[kf][0] if matcher.name == "orb" else LightGlueMatcher.points(cache[kf])
            depth = np.load(args.depth_dir / f"{frames[kf].stem}.npy").astype(np.float32)
            pts, valid = backproject(uv_k[m[:, 1]] if len(m) else np.zeros((0, 2)), depth, k, cam_poses[kf])
            est, n = pnp(pts[valid], uv_q[m[:, 0]][valid] if len(m) else np.zeros((0, 2)), k)
            times_ms.append(1000 * (time.perf_counter() - t0))
            inliers.append(n)
            if est is not None:
                e_t, e_r = pose_error(est, cam_poses[q])
                errs.append((e_t, e_r))
                ok_count += e_t < 0.2 and e_r < 5.0
        report[matcher.name] = {
            "success_rate": ok_count / max(1, len(pairs)),
            "pnp_solved_rate": len(errs) / max(1, len(pairs)),
            "inliers_median": float(np.median(inliers)) if inliers else 0,
            "pos_err_median_m": float(np.median([e[0] for e in errs])) if errs else None,
            "ms_per_pair_median": float(np.median(times_ms)),
        }
        print(matcher.name, json.dumps(report[matcher.name], ensure_ascii=False))
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
