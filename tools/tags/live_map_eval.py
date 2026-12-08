"""實車完整模式的建圖紀錄（lap_records.npz：live_mapper 實際用的深度與 map 座標相機位姿＋迴環修正）重建地圖，用貼紙評估（091）。
- 貼紙位置：近距離偵測（< near m）× 最近一筆紀錄的位姿（|dt| ≤ 0.1 s），同一張貼紙相隔 > 8 s 的造訪分開算，造訪間的位置差 = 殘留漂移
- 走過的格被標障礙：紀錄的 base xy 所在格
- 貼紙後方被標可走：相機→貼紙方向、貼紙後 0.2–1.0 m
用法：.pixi/envs/default/bin/python tools/tags/live_map_eval.py <run> [near_m]"""
import json, sys
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from mapping.occupancy import OccupancyMapper, MapperParams, GridSpec
from nav.live_mapper import replay_records, record_intrinsics
from nav.posegraph import correction_matrix2, interpolate_corrections
from nav.slam_tf_bridge import partial_loop_correction

run = Path(sys.argv[1]); near = float(sys.argv[2]) if len(sys.argv) > 2 else 1.2
z = np.load(run / "lap_records.npz")
T, st, dist, xy = z["t_map_cam"], np.asarray(z["stamps"], float), z["dist"], z["xy"]
loop = json.loads(str(z["loop"]))
def make_corr(use_loop: bool):
    if use_loop and "keyframes" in loop:
        nodes = np.array(loop["keyframes"], float); nodes = nodes[np.argsort(nodes[:, 0])]
        return lambda d, s: correction_matrix2(interpolate_corrections(nodes[:, 0], nodes[:, 1:], s))
    if use_loop and "center" in loop:
        tot = max(float(dist[-1]), 1e-6)
        return lambda d, s: partial_loop_correction(loop["center"], loop["shift_xy"], loop["yaw"], min(d / tot, 1.0))
    return lambda d, s: np.eye(4)
det = np.load(run / "tags_det.npz")["det"]
spec = GridSpec(0.05, (-10.0, -10.0), (400, 400))
cell = lambda p: (int((p[0] + 10) / 0.05), int((p[1] + 10) / 0.05))
print(f"紀錄 {len(st)} 張、迴環 {sorted(loop)[:4]}")
for use_loop, mr in [(False, 1.5), (True, 1.5), (True, 2.5)]:
    corr = make_corr(use_loop)
    m = OccupancyMapper(spec, MapperParams(max_range=mr))
    recs = list(zip(z["depth"], T, xy, dist, st))
    replay_records(m, recs, tuple(z["intrinsics"]), 0.0, correction=corr if use_loop else None)
    occ, free = m.logodds > 0.6, m.logodds < -0.6
    path = {cell((corr(d, s) @ np.array([p[0], p[1], 0, 1]))[:2]) for p, d, s in zip(xy, dist, st)}
    on_path = np.mean([occ[j, i] for i, j in path])
    # 貼紙：每次造訪的位置
    visits = {}
    for row in det:
        if np.linalg.norm(row[2:5]) > near:
            continue
        k = int(np.argmin(np.abs(st - row[0])))
        if abs(st[k] - row[0]) > 0.1:
            continue
        M = corr(dist[k], st[k]) @ T[k]
        p = (M @ np.array([*row[2:5], 1.0]))[:3]
        v = visits.setdefault(int(row[1]), [])
        if not v or row[0] - v[-1][-1][0] > 8:
            v.append([])
        v[-1].append((row[0], p, M[:3, 3]))
    spreads, behind = [], []
    for tid, vs in visits.items():
        cs = [np.median([q[1] for q in v], axis=0) for v in vs if len(v) >= 3]
        if len(cs) > 1:
            spreads.append(max(np.linalg.norm(c[:2] - cs[0][:2]) for c in cs[1:]))
        allp = [q for v in vs for q in v]
        c = np.median([q[1] for q in allp], axis=0); cam = np.median([q[2] for q in allp], axis=0)
        d = (c[:2] - cam[:2]) / np.linalg.norm(c[:2] - cam[:2])
        for s_ in np.arange(0.2, 1.01, 0.05):
            i, j = cell(c[:2] + s_ * d); behind.append(free[j, i])
    tag = f"{'迴環修正' if use_loop else '不修正'} {mr} m"
    print(f"{tag:12s} 障礙 {occ.sum() * .0025:5.1f} m²  可走 {free.sum() * .0025:5.1f} m²  走過的格被標障礙 {on_path:5.1%}  "
          f"貼紙後方被標可走 {np.mean(behind):.0%}  重複造訪的貼紙 {len(spreads)} 張、位置差 中位 {np.median(spreads) if spreads else float('nan'):.2f} m、最大 {max(spreads) if spreads else float('nan'):.2f} m")
    img = np.full(occ.shape, 205, np.uint8); img[free] = 254; img[occ] = 0
    vis = cv2.cvtColor(np.flipud(img).copy(), cv2.COLOR_GRAY2BGR)
    for i, j in path:
        vis[399 - j, i] = (0, 0, 255)
    for tid, vs in visits.items():
        c = np.median([q[1] for v in vs for q in v], axis=0); i, j = cell(c[:2])
        cv2.circle(vis, (i, 399 - j), 2, (0, 170, 0), -1)
    cv2.imwrite(str(run / f"live_map_{'loop' if use_loop else 'raw'}_{mr}.png"), vis)
