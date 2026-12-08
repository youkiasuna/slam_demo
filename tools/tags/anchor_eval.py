"""單張錨點 vs 實際接續（093）：把建圖圈恢復後的錨點換成各個候選，看終點對起點的迴環量測還剩多少。
貼紙在 12-08 都是恢復後才看到，整段平移不改變貼紙分數，所以用迴環殘差比。候選是 reloc.log 記下的值（12-08 full090）。
用法：.pixi/envs/default/bin/python tools/tags/anchor_eval.py outputs/real/full090_20261208_161934"""
import json, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from nav.posegraph import (lap_graph, pose2, rel2, correction2, correction_matrix2, interpolate_corrections, wrap)
from nav.slam_tf_bridge import partial_loop_correction
import pickle

run = Path(sys.argv[1])
d = pickle.load(open(run / "lap_keyframes.pkl", "rb"))
kfs = [SimpleNamespace(**k) for k in d["keyframes"]]
intr, L = d["intr"], d["loop"]
z = np.load(run / "lap_records.npz")
T, st = z["t_map_cam"], np.asarray(z["stamps"], float)
live = json.loads(str(z["loop"]))
det = np.load(run / "tags_det.npz")["det"]
t0 = kfs[0].stamp

def tag_visits(corr):
    """corr(t) → 4×4；回傳每張貼紙各次造訪（1.2 m 內、≥ 3 筆）的中位位置。"""
    out = {}
    for row in det:
        if np.linalg.norm(row[2:5]) > 1.2:
            continue
        k = int(np.argmin(np.abs(st - row[0])))
        if abs(st[k] - row[0]) > 0.1:
            continue
        p = (corr(st[k]) @ T[k] @ np.array([*row[2:5], 1.0]))[:2]
        v = out.setdefault(int(row[1]), [])
        if not v or row[0] - v[-1][-1][0] > 8:
            v.append([])
        v[-1].append((row[0], p))
    return {tid: [(v[0][0] - t0, np.median([q[1] for q in v], axis=0)) for v in vs if len(v) >= 3] for tid, vs in out.items()}

def score(corr):
    """每張貼紙所有造訪兩兩之間的最大位置差 → (中位, 最大, 各張)"""
    per = {}
    for tid, vs in tag_visits(corr).items():
        if len(vs) > 1:
            per[tid] = max(np.linalg.norm(a[1] - b[1]) for i, a in enumerate(vs) for b in vs[i + 1:])
    v = np.array(list(per.values()))
    return np.median(v), v.max(), per

import math
from nav.relocalizer import se3, rot_z
A = se3(rot_z(math.radians(105.0)), (0.37, 0.63, 0.0))
tr = 1796718064.03
cands = {"實際接續 (0.37,0.63,105.0)": (0.37, 0.63, 105.0), "單張1 (2.22,0.31,113.7)": (2.22, 0.31, 113.7),
         "單張2 (2.10,0.28,113.3)": (2.10, 0.28, 113.3), "單張3 (2.07,0.44,106.6)": (2.07, 0.44, 106.6),
         "單張1+2 中位 (2.16,0.30,113.5)": (2.16, 0.295, 113.5), "三張中位 (2.10,0.31,111.1)": (2.10, 0.31, 111.1),
         "位姿圖修正後 (2.30,0.51,99.1)": (2.30, 0.51, 99.1)}
for yawtest in (99.1, 105.0, 113.5):
    cands[f"位置 (2.16,0.30) 朝向 {yawtest}"] = (2.16, 0.30, yawtest)
Tv = np.asarray(L["t_map_cam_vio"]); LF = partial_loop_correction(L["center"], L["shift_xy"], L["yaw"], 1.0)
print(f"終點迴環量測：漂移 {np.hypot(*L['shift_xy']):.2f} m、{np.degrees(L['yaw']):.1f}°；走了 {L['traveled']:.1f} m")
for name, (x, y, yw) in cands.items():
    D = se3(rot_z(math.radians(yw)), (x, y, 0.0)) @ np.linalg.inv(A)
    R = (LF @ Tv) @ np.linalg.inv(D @ Tv)
    print(f"{name:32s} 換成這個錨點後，終點對起點剩 {np.hypot(*((LF @ Tv)[:2,3] - (D @ Tv)[:2,3])):.2f} m、{math.degrees(math.atan2(R[1,0], R[0,0])):+.1f}°")
from nav.relocalizer import view_fallback
cam = se3(rot_z(math.radians(-90.0)), (0.065, -0.115, 0.0))   # base (0, 0.08, -90°) + 相機外參 (0.195, 0.065)
cam3 = se3(rot_z(math.radians(-90.0)), (0.065, -0.175, 0.0))  # 第三個視角 base (0, 0.02)
vs = [(0, cam, None, None, se3(rot_z(math.radians(113.7)), (2.22, 0.31, 0)), 20, np.array([0, .08])),
      (0, cam, None, None, se3(rot_z(math.radians(113.3)), (2.10, 0.28, 0)), 23, np.array([0, .08])),
      (0, cam3, None, None, se3(rot_z(math.radians(106.6)), (2.07, 0.44, 0)), 22, np.array([0, .02]))]
xy, yw, k, n = view_fallback(vs, (-0.58, -0.83), None, 0.15, 3.0, math.radians(105.0))
print(f"新規則錨點 ({xy[0]:.2f}, {xy[1]:.2f}, {math.degrees(yw):.1f}°)、{k} 個視角 {n} 點")
for name, (x, y, w) in {"實際接續": (0.37, 0.63, 105.0), "新規則": (xy[0], xy[1], math.degrees(yw))}.items():
    D = se3(rot_z(math.radians(w)), (x, y, 0.0)) @ np.linalg.inv(A)
    R = (LF @ Tv) @ np.linalg.inv(D @ Tv)
    print(f"{name}：終點對起點剩 {np.hypot(*((LF @ Tv)[:2,3] - (D @ Tv)[:2,3])):.2f} m、{math.degrees(math.atan2(R[1,0], R[0,0])):+.1f}°")
