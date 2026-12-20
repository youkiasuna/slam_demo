"""重算實車貼紙量距（更新紀錄 089、報告 3.5.3）各距離區間的深度相對誤差中位數，和 docs/report/data/08_real_depth_error.csv 比對。

資料：outputs/real/tags1208rec_20261208_150929/tag_depth_eval.npz（732 筆；不進 git）。
「真值」是貼紙已知尺寸（12 張貼紙）以 PnP 求得的距離 z_pnp，不是捲尺實量；PnP 本身有誤差，所以這是「相對貼紙估距的誤差」。
誤差 = 深度模型在貼紙中心的深度 / z_pnp − 1，取各區間的中位數。
要用 pixi 環境（需要 numpy）：pixi run python report_evidence/tools/recompute_sticker_depth.py
"""
import csv
import glob
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "report_evidence", "experiment_results", "depth_and_distill")
os.makedirs(OUT, exist_ok=True)
z = np.load(glob.glob(os.path.join(ROOT, "outputs/real/tags1208rec_*/tag_depth_eval.npz"))[0], allow_pickle=True)
a, c = z["rows"], [str(x) for x in z["cols"]]
ref = a[:, c.index("z_pnp")]
bins = [(0, .75), (.75, 1.25), (1.25, 2), (2, 3), (3, 6)]
names = ["< 0.75", "0.75–1.25", "1.25–2", "2–3", "3–6"]
rows = []
for col in ("da3_raw", "da3_cal", "stu_cal", "stu_raw"):
    d = a[:, c.index(col)]
    for (lo, hi), nm in zip(bins, names):
        k = (ref >= lo) & (ref < hi) & np.isfinite(d) & (d > 0)
        rows.append(dict(distance_m=nm, method=col, samples=int(k.sum()), median_error_pct=round(float(np.median(d[k] / ref[k] - 1) * 100), 4)))
with open(os.path.join(OUT, "sticker_depth_error_recomputed.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
old = {(r["distance_m"], r["method"]): r for r in csv.DictReader(open(os.path.join(ROOT, "docs/report/data/08_real_depth_error.csv"), encoding="utf-8"))}
bad = 0
for r in rows:
    o = old.get((r["distance_m"], r["method"]))
    if o is None:
        continue
    same = int(o["samples"]) == r["samples"] and abs(float(o["median_error_pct"]) - r["median_error_pct"]) < 1e-3
    bad += not same
print(f"總樣本 {len(a)}；與 docs/report/data/08_real_depth_error.csv 比對 {len([1 for r in rows if (r['distance_m'], r['method']) in old])} 格，不一致 {bad} 格")
for r in rows:
    if r["method"] in ("da3_raw", "stu_cal", "da3_cal"):
        print(r)
