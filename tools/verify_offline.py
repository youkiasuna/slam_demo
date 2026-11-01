"""離線 OpenVINS 結果重算（更新紀錄 065）：從每份錄影的 slam/<標籤>/eval_<標籤>.json 印出報告表格用的欄位。

  pixi run python tools/verify_offline.py <錄影前綴> <標籤,...> [種子,...]
  例：pixi run python tools/verify_offline.py wheel058 mono,mono_wheel,stereo 33,3,57
欄位：ATE SE3、尺度、10 s 尺度誤差中位、暴衝 + 塌縮段 / 總段數、RPE/1m、終點漂移 %、每幀 p50（ms）。"""
import glob
import json
import os
import sys
pre, labels = sys.argv[1], sys.argv[2].split(",")
seeds = sys.argv[3].split(",") if len(sys.argv) > 3 else ["3", "33", "57"]
def get(run, lab):
    f = f"{run}/slam/{lab}/eval_{lab}.json"
    return json.load(open(f)) if os.path.exists(f) else None
def fmt(x, k):
    if x is None: return "—"
    v = x.get(k)
    if k == "ate_se3_m": return f"{v:.1e}" if v > 50 else f"{v:.3f}"
    if k == "segment_scale": s = x[k]; return f"{100*s['median_abs_err']:.1f}%"
    return f"{v:.3f}" if isinstance(v, float) else str(v)
for exc in ("strong", "weak"):
    runs = {s: (sorted(glob.glob(f"outputs/runs/{pre}_seed{s}_{exc}_*")) or [None])[-1] for s in seeds}
    print(f"== {pre} {exc}（{', '.join('s'+s for s in seeds)}）")
    for lab in labels:
        rows = [get(runs[s], lab) if runs[s] else None for s in seeds]
        ate = " / ".join(fmt(r, "ate_se3_m") for r in rows)
        sc = " / ".join(fmt(r, "scale") for r in rows)
        rpe = " / ".join(fmt(r, "rpe_1m_m") for r in rows)
        p50 = " / ".join(f"{r['frame_time_ms']['p50']:.0f}" if r and isinstance(r.get('frame_time_ms'), dict) and 'p50' in r['frame_time_ms'] else "—" for r in rows)
        seg = " / ".join(f"{100*r['segment_scale']['median_abs_err']:.1f}%" if r else "—" for r in rows)
        bl = " / ".join(f"{r['segment_scale']['blowup_windows']}+{r['segment_scale']['collapse_windows']}/{r['segment_scale']['windows']}" if r else "—" for r in rows)
        end = " / ".join(f"{r['end_error_pct_of_path']:.2f}" if r else "—" for r in rows)
        print(f"  {lab:20s} ATE {ate} | 尺度 {sc} | 10s {seg} | 暴+塌/段 {bl} | RPE {rpe} | 終點% {end} | p50 {p50}")
