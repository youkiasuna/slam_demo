"""導航中的定位 vs 貼紙（095）：建圖圈（迴環修正後）定出每張貼紙的 map 位置，再用導航時記錄的 t_map_cam（nav_depth.npz）
算同一張貼紙的位置；兩者差多少就是當時定位的誤差（加上貼紙 PnP 本身的誤差）。只用 2 m 內的偵測，每次造訪取中位。
用法：.pixi/envs/default/bin/python tools/tags/nav_tag_check.py <run>（先跑 tools/tags/detect.py 產生 tags_det.npz）"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from nav.posegraph import correction_matrix2, interpolate_corrections

R = Path(sys.argv[1])
det = np.load(R / "tags_det.npz")["det"]
lr = np.load(R / "lap_records.npz"); T, st = lr["t_map_cam"], lr["stamps"].astype(float)
K = np.array(json.load(open(R / "loop_closure.json"))["keyframes"])
lap = {}
for row in det:
    if np.linalg.norm(row[2:5]) > 1.5:
        continue
    k = int(np.argmin(np.abs(st - row[0])))
    if abs(st[k] - row[0]) > 0.1:
        continue
    C = correction_matrix2(interpolate_corrections(K[:, 0], K[:, 1:], st[k]))
    lap.setdefault(int(row[1]), []).append((C @ T[k] @ np.array([*row[2:5], 1.0]))[:2])
lap = {i: np.median(v, axis=0) for i, v in lap.items() if len(v) >= 3}
nd = np.load(R / "nav_depth.npz"); NT, ns = nd["t_map_cam"], nd["stamps"].astype(float)
t0 = st[0]
visits = {}
for k, s in enumerate(ns):
    for row in det[(np.abs(det[:, 0] - s) < 0.12) & (np.linalg.norm(det[:, 2:5], axis=1) < 2.0)]:
        i = int(row[1])
        if i in lap:
            visits.setdefault((round(s - t0), i), []).append(np.linalg.norm((NT[k] @ np.array([*row[2:5], 1.0]))[:2] - lap[i]))
print(f"建圖圈定出 {len(lap)} 張貼紙；導航中的造訪（建圖圈開始後秒數、ID、偵測數、和建圖圈位置差 中位 / 最大）：")
for (t, i), e in sorted(visits.items()):
    print(f"  {t:5d} s  ID {i:2d}  {len(e):2d} 筆  {np.median(e):.2f} / {np.max(e):.2f} m")
