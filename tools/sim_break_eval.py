"""092：模擬閉環輪次離線重跑建圖圈位姿圖，比較「重新錨定處斷開相鄰邊」（lap_graph breaks）前後的地圖偏移（lap_records 的 base xy
套節點修正後對 truth.tum）。斷點：關鍵幀有 after_recovery 就用；舊紀錄沒有時用相鄰關鍵幀相隔 > gap_s 秒推斷。
用法：.pixi/envs/default/bin/python tools/sim_break_eval.py <run 目錄>...（每個 run 要有 lap_keyframes.pkl、lap_records.npz、truth.tum）"""
import json, pickle, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from nav.posegraph import lap_graph, pose2, correction2
from nav.slam_tf_bridge import partial_loop_correction
from eval_nav_map_relative import corrected_record_xy, load_tum

GAP_S = 10.0

def nodes_for(kfs, intr, L, extra, breaks):
    last = pose2(L["t_map_cam_vio"])
    last_corr = pose2(partial_loop_correction(L["center"], L["shift_xy"], L["yaw"], 1.0) @ L["t_map_cam_vio"])
    opt, n = lap_graph(kfs, intr, last, last_corr, extra_edges=extra, support={"min_support": 1}, vio_gate=False, breaks=breaks)
    p0 = [pose2(k.t_map_cam) for k in kfs]
    nodes = [[k.stamp, *correction2(p0[i], opt[i])] for i, k in enumerate(kfs)] + [[L["stamp"], *correction2(last, opt[-1])]]
    return nodes, n

rows = []
for run in map(Path, sys.argv[1:]):
    try:
        d = pickle.load(open(run / "lap_keyframes.pkl", "rb"))
        z = np.load(run / "lap_records.npz"); tr = load_tum(run / "truth.tum")
    except Exception as e:
        print(f"{run.name[:44]:44s} 略過（{type(e).__name__}）"); continue
    L = d["loop"]
    if L.get("open") or "t_map_cam_vio" not in L:
        print(f"{run.name[:44]:44s} 略過（沒有迴環量測）"); continue
    kfs = [SimpleNamespace(**k) for k in d["keyframes"]]
    breaks = [k for k, kf in enumerate(kfs) if getattr(kf, "after_recovery", False)] or \
             [k for k in range(1, len(kfs)) if kfs[k].stamp - kfs[k - 1].stamp > GAP_S]
    extra = [(i, j, np.asarray(m)) for i, j, m, inl in d["loop_edges"] if inl >= 100]
    stored = json.loads(str(z["loop"]))
    t = np.asarray(z["stamps"], float)
    ti = np.clip(np.searchsorted(tr[:, 0], t), 0, len(tr) - 1)
    def off(loop):
        xy = corrected_record_xy(z["xy"], z["dist"], t, loop)
        e = np.linalg.norm(tr[ti, 1:3] - xy, axis=1)
        return np.median(e), e.max()
    base, n = nodes_for(kfs, d["intr"], L, extra, [])
    brk, _ = nodes_for(kfs, d["intr"], L, extra, breaks)
    r_st, r_raw = off(stored), off({})
    r_base, r_brk = off({"keyframes": base}), off({"keyframes": brk})
    gaps = [f"{kfs[k].stamp - kfs[k - 1].stamp:.0f}s" for k in breaks]
    print(f"{run.name[:44]:44s} 斷點 {breaks}（{'/'.join(gaps) or '-'}）外觀邊 {n:2d}  地圖偏移 中位/最大：不修正 {r_raw[0]:.2f}/{r_raw[1]:.2f}  "
          f"即時 {r_st[0]:.2f}/{r_st[1]:.2f}  重跑 {r_base[0]:.2f}/{r_base[1]:.2f}  斷開 {r_brk[0]:.2f}/{r_brk[1]:.2f}")
    rows.append((bool(breaks), r_raw, r_st, r_base, r_brk))
if rows:
    for label, sel in [("有斷點", [r for r in rows if r[0]]), ("沒有斷點", [r for r in rows if not r[0]])]:
        if sel:
            m = lambda k: np.median([r[k][0] for r in sel])
            print(f"{label} {len(sel)} 輪：地圖偏移中位數的中位 不修正 {m(1):.2f}、即時 {m(2):.2f}、重跑 {m(3):.2f}、斷開 {m(4):.2f}")
