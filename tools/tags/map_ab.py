"""同一條 VIO 軌跡（odom 座標）、不同深度 → 柵格地圖；用貼紙與走過的路評估。
.pixi/envs/default/bin/python tools/tags/map_ab.py <run> <offline_map 標籤（用它的 slam_base.tum）>；先跑 detect.py、dump_frames.py、depth_all.py"""
import json, sys
from pathlib import Path
import numpy as np, cv2
from scipy.spatial.transform import Rotation as Rot
ROOT = Path("/media/ee303/1tb/slam_demo"); sys.path.insert(0, str(ROOT))
from mapping.occupancy import OccupancyMapper, MapperParams, GridSpec
from drive.depth_safety import apply_floor_fit

run = Path(sys.argv[1]); traj = run / "offline_map" / sys.argv[2] / "slam_base.tum"
outdir = run / "ab_maps"; outdir.mkdir(exist_ok=True)
K = np.load(run / "tags_det.npz")["K"]; intr = (K[0, 0] / 4, K[1, 1] / 4, K[0, 2] / 4, K[1, 2] / 4)
ft = np.load(run / "frames5_t.npy"); dd = np.load(run / "depth_all.npz")
tum = np.loadtxt(traj)
def rpy(x, y, z, r, p, yw):
    m = np.eye(4); m[:3, :3] = Rot.from_euler("xyz", [r, p, yw]).as_matrix(); m[:3, 3] = [x, y, z]; return m
T_base_opt = rpy(0.195, 0.065, 0.08, -0.021293, -0.0521853, 0) @ rpy(0, 0, 0, -1.5708, 0, -1.5708)
def pose(t):
    i = int(np.argmin(np.abs(tum[:, 0] - t)))
    if abs(tum[i, 0] - t) > 0.05:
        return None
    m = np.eye(4); m[:3, :3] = Rot.from_quat(tum[i, 4:8]).as_matrix(); m[:3, 3] = tum[i, 1:4]
    return m @ T_base_opt
poses = [pose(t) for t in ft]

# 貼紙位置（近距離偵測，同一座標系）
det = np.load(run / "tags_det.npz")["det"]
tags = {}
for row in det:
    if np.linalg.norm(row[2:5]) > 1.2:
        continue
    p = pose(row[0])
    if p is not None:
        tags.setdefault(int(row[1]), []).append(np.r_[(p @ np.array([*row[2:5], 1.0]))[:3], p[:3, 3]])
tags = {k: np.median(np.array(v), axis=0) for k, v in tags.items()}   # 貼紙 xyz + 看到它時的相機 xyz（中位）

spec = GridSpec(0.05, (-10.0, -10.0), (400, 400))
def to_cell(xy):
    return int((xy[0] + 10) / 0.05), int((xy[1] + 10) / 0.05)
path_cells = {to_cell(r[1:3]) for r in tum}

def depth_of(model, mode, k):
    d = dd[model + "_depth"][k].astype(np.float32)
    if mode == "raw":
        return d
    a, b = dd[model + "_filt"][k]
    return apply_floor_fit(d, a, b)

variants = [("stu", "floor", 2.5), ("stu", "raw", 2.5), ("da3", "floor", 2.5), ("da3", "raw", 2.5),
            ("da3", "floor", 1.5), ("da3", "raw", 1.5), ("da3", "raw", 4.0)]
print(f"畫面 {len(ft)}、有位姿 {sum(p is not None for p in poses)}、貼紙 {len(tags)} 張、走過的格 {len(path_cells)}")
for model, mode, mr in variants:
    m = OccupancyMapper(spec, MapperParams(max_range=mr, pixel_stride=2))
    for k, p in enumerate(poses):
        if p is not None:
            m.integrate(depth_of(model, mode, k), intr, p)
    lo = m.logodds; occ = lo > 0.6; free = lo < -0.6
    dt = cv2.distanceTransform((~occ).astype(np.uint8), cv2.DIST_L2, 5) * 0.05   # [j, i]
    td = []
    for tid, c in tags.items():
        i, j = to_cell(c[:2]); td.append(dt[j, i])
    td = np.array(td)
    behind = []   # 貼紙後方 0.2–1.0 m（沿相機→貼紙方向）被標成可走的比例：看穿牆
    for tid, c in tags.items():
        d = c[:2] - c[3:5]; d /= np.linalg.norm(d)
        for s_ in np.arange(0.2, 1.01, 0.05):
            i, j = to_cell(c[:2] + s_ * d); behind.append(free[j, i])
    behind = np.mean(behind)
    on_path = np.mean([occ[j, i] for i, j in path_cells])
    name = f"{model}_{mode}_{mr}"
    print(f"{name:16s} 障礙 {occ.sum() * .0025:5.1f} m²  可走 {free.sum() * .0025:5.1f} m²  走過的格被標障礙 {on_path:5.1%}  "
          f"貼紙到最近障礙 中位 {np.median(td):.2f} m、≤0.15 m {np.sum(td <= 0.15)}/{len(td)}、最大 {td.max():.2f}  貼紙後方被標可走 {behind:.0%}")
    img = np.full(occ.shape, 205, np.uint8); img[free] = 254; img[occ] = 0
    vis = cv2.cvtColor(np.flipud(img).copy(), cv2.COLOR_GRAY2BGR)
    for i, j in path_cells:
        vis[399 - j, i] = (0, 0, 255)
    for tid, c in tags.items():
        i, j = to_cell(c[:2]); cv2.circle(vis, (i, 399 - j), 2, (0, 170, 0), -1)
    cv2.imwrite(str(outdir / f"{name}.png"), vis)
