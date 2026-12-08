"""迴環修正 vs 貼紙（092）：用完整模式存的 lap_keyframes.pkl 離線重跑位姿圖（nav/posegraph.lap_graph），比較不同做法讓
「同一張貼紙相隔 > 8 s 的造訪」位置差多少，並列出每條迴環邊隱含的 VIO 漂移。
用法：.pixi/envs/default/bin/python tools/tags/loop_eval.py <run>"""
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

def from_nodes(nodes):
    nodes = np.array(nodes, float); nodes = nodes[np.argsort(nodes[:, 0])]
    return lambda t: correction_matrix2(interpolate_corrections(nodes[:, 0], nodes[:, 1:], t))

last = pose2(L["t_map_cam_vio"])
loop_frame = partial_loop_correction(L["center"], L["shift_xy"], L["yaw"], 1.0)
last_corr = pose2(loop_frame @ L["t_map_cam_vio"])
extra_all = [(i, j, np.asarray(m), inl) for i, j, m, inl in d["loop_edges"]]
poses0 = np.array([pose2(k.t_map_cam) for k in kfs])

def run_graph(close=True, min_inl=100, min_support=1, edges_filter=None, breaks=(), break_weight=1e-3):
    extra = [(i, j, m) for i, j, m, inl in extra_all if inl >= min_inl and (edges_filter is None or edges_filter(i, j, m))]
    opt, n = lap_graph(kfs, intr, last if close else None, last_corr if close else None, extra_edges=extra,
                       support={"min_support": min_support}, vio_gate=False,
                       breaks=breaks, break_weight=break_weight)
    nodes = [[k.stamp, *correction2(poses0[i], opt[i])] for i, k in enumerate(kfs)]
    if close:
        nodes.append([L["stamp"], *correction2(last, opt[-1])])
    return nodes, n

# 失效後重新錨定的位置：關鍵幀有 after_recovery 就用它，舊紀錄沒有時用相鄰關鍵幀相隔 > 10 s 推斷
BREAKS = [k for k, kf in enumerate(kfs) if getattr(kf, "after_recovery", False)] or \
         [k for k in range(1, len(kfs)) if kfs[k].stamp - kfs[k - 1].stamp > 10.0]
print(f"重新錨定處（斷開的相鄰邊）：關鍵幀 {BREAKS}")
print(f"關鍵幀 {len(kfs)}、外觀迴環候選 {len(extra_all)}（內點 ≥ 100 的 {sum(e[3] >= 100 for e in extra_all)}）、"
      f"迴環量測：終點對起點漂移 {np.hypot(*L['shift_xy']):.2f} m、{np.degrees(L['yaw']):.1f}°")
# 每條外觀迴環邊隱含的漂移：量測（i 在 j 座標系）和 VIO 的相對位姿差
print("\n外觀迴環邊（內點 ≥ 100）：走過距離 j → i、隱含漂移")
for i, j, m, inl in extra_all:
    if inl < 100:
        continue
    r = m - rel2(poses0[j], poses0[i]); r[2] = wrap(r[2])
    print(f"  {kfs[j].traveled:5.1f} m（t{kfs[j].stamp - t0:4.0f}）→ {kfs[i].traveled:5.1f} m（t{kfs[i].stamp - t0:4.0f}）"
          f" 內點 {inl:3d}  漂移 {np.hypot(*r[:2]):.2f} m、{np.degrees(r[2]):+5.1f}°")
print()
variants = {"不修正": lambda t: np.eye(4), "即時實際用的": from_nodes(live["keyframes"])}
for name, kw in [("重跑：迴環量測＋外觀邊", {}), ("只有外觀邊（沒有終點對起點）", {"close": False}),
                 ("只有終點對起點", {"min_inl": 10 ** 9})] + [(f"重新錨定處斷開 ×{w:g}", {"breaks": BREAKS, "break_weight": w})
                                                           for w in (0.1, 1e-2, 1e-3)]:
    nodes, n = run_graph(**kw)
    variants[f"{name}（{n} 條外觀邊）"] = from_nodes(nodes)
for name, corr in variants.items():
    med, mx, per = score(corr)
    print(f"{name:28s} 貼紙重複造訪位置差 中位 {med:.2f} m、最大 {mx:.2f} m  " + " ".join(f"{k}:{v:.2f}" for k, v in sorted(per.items())))
