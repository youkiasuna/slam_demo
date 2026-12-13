"""119：建圖圈地圖偏移拆成剛體平移/旋轉和剛體對齊後的殘差，並分時段列出（用 sim_break_eval 的讀檔）。
用法：.pixi/envs/default/bin/python tools/map_rigid_offset.py <run 目錄>..."""
import sys, json, numpy as np
from pathlib import Path
sys.path.insert(0, "tools"); sys.argv_save = sys.argv[1:]; sys.argv = sys.argv[:1]
import sim_break_eval as S
for run in map(Path, sys.argv_save):
    z = np.load(run / "lap_records.npz"); tr = S.load_tum(run / "truth.tum")
    t = np.asarray(z["stamps"], float); ti = np.clip(np.searchsorted(tr[:, 0], t), 0, len(tr) - 1)
    xy = S.corrected_record_xy(z["xy"], z["dist"], t, json.loads(str(z["loop"]))); g = tr[ti, 1:3]
    e = np.linalg.norm(g - xy, axis=1)
    a, b = xy - xy.mean(0), g - g.mean(0); U, _, Vt = np.linalg.svd(a.T @ b); R = (U @ Vt).T
    if np.linalg.det(R) < 0: Vt[-1] *= -1; R = (U @ Vt).T
    al = (R @ a.T).T + g.mean(0); er = np.linalg.norm(g - al, axis=1)
    q = np.array_split(np.arange(len(e)), 4)
    print(f"{run.name[:8]} 原 中位/最大 {np.median(e):.2f}/{e.max():.2f}  剛體對齊後 {np.median(er):.2f}/{er.max():.2f}  "
          f"對齊量 平移 {np.linalg.norm(g.mean(0)-xy.mean(0)):.2f} m 旋轉 {np.degrees(np.arctan2(R[1,0],R[0,0])):.1f}°  四段中位 {[round(float(np.median(e[i])),2) for i in q]}")
    t0 = t[0]; segs = [(0, 5), (5, 30), (30, 45), (45, 80), (80, 1e9)]
    print("   時段誤差(原/不修正):", " ".join(f"{a}-{b if b<1e9 else 'end'}s {np.median(e[(t-t0>=a)&(t-t0<b)]) if ((t-t0>=a)&(t-t0<b)).any() else float('nan'):.2f}/"
          f"{np.median(np.linalg.norm(g-np.asarray(z['xy'])[:len(g)],axis=1)[(t-t0>=a)&(t-t0<b)]) if ((t-t0>=a)&(t-t0<b)).any() else float('nan'):.2f}" for a, b in segs))
