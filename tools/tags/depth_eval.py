"""貼紙 PnP 深度（光學 z）對照單目深度：學生 / DA3，原始輸出與逐張地板逆深度校正。
用法（depth 環境）：pixi run -e depth python tools/tags/depth_eval.py <run> <out.npz>；先跑 detect.py、dump_tag_frames.py"""
import json, sys
from pathlib import Path
import numpy as np, cv2

ROOT = Path("/media/ee303/1tb/slam_demo")
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "depth"))
from drive.depth_safety import Geometry, floor_fit, apply_floor_fit
from distill.student import StudentDepth
from da3_model import load_da3, predict_metric_depth

run = Path(sys.argv[1]); out = sys.argv[2]
d = np.load(run / "tags_det.npz"); det = d["det"]; K = d["K"]
geo = Geometry.from_manifest(json.loads((run / "car/car.json").read_text()))
want = {}
for row in det:
    want.setdefault(round(row[0], 4), []).append(row)
stamps = sorted(want)[::2]           # 每兩張有偵測的畫面取一張
keep = set(stamps)
student = StudentDepth(ROOT / "outputs/distill/student_real/best.pt")
da3 = load_da3()
fr = np.load(run / "tag_frames.npz")
rows = []
for s, rgb in zip(fr["t"], fr["rgb"]):
    s = round(float(s), 4)
    rgb = np.ascontiguousarray(rgb)
    class m: height, width = rgb.shape[:2]
    preds = {"student": student(rgb), "da3": predict_metric_depth(da3, rgb, K, 378)}
    for row in want[s]:
        tid, z_pnp, side = int(row[1]), row[4], row[8]
        cx, cy = row[9], row[10]
        rec = [s, tid, z_pnp, np.linalg.norm(row[2:5]), side, cx, cy]
        for name, dep in preds.items():
            dep = cv2.resize(dep.astype(np.float32), (m.width, m.height), interpolation=cv2.INTER_NEAREST) if dep.shape != (m.height, m.width) else dep
            rr = max(2, int(side * 0.25))
            patch = dep[int(cy) - rr:int(cy) + rr + 1, int(cx) - rr:int(cx) + rr + 1]
            raw = float(np.median(patch))
            fit = floor_fit(dep, geo)
            cal = float(np.median(apply_floor_fit(patch, *fit))) if fit else np.nan
            rec += [raw, cal, fit[0] if fit else np.nan, fit[1] if fit else np.nan]
        rows.append(rec)
a = np.array(rows)
np.savez(out, rows=a, cols="t id z_pnp range side cx cy stu_raw stu_cal stu_a stu_b da3_raw da3_cal da3_a da3_b".split())
print(f"畫面 {len(stamps)}、貼紙樣本 {len(a)}")
z = a[:, 2]
for name, ci in [("學生 原始", 7), ("學生 地板校正", 8), ("DA3 原始", 11), ("DA3 地板校正", 12)]:
    print(name)
    for lo, hi in [(0, .75), (.75, 1.25), (1.25, 2), (2, 3), (3, 6)]:
        m = (z >= lo) & (z < hi) & np.isfinite(a[:, ci]) & (a[:, ci] > 0)
        if m.sum() < 3:
            continue
        rel = a[m, ci] / z[m] - 1
        print(f"  z {lo}–{hi} m: n={m.sum():3d}  中位相對誤差 {np.median(rel):+.0%}  |誤差| 中位 {np.median(np.abs(a[m, ci] - z[m])):.2f} m  90% {np.percentile(np.abs(a[m, ci] - z[m]), 90):.2f} m")
