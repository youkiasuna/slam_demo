"""用法：pixi run -e depth python tools/tags/depth_all.py <run>  → <run>/depth_all.npz
depth 環境：每張畫面跑學生 / DA3，存降取樣 4 倍的原始深度與逐張地板擬合（a, b）與 FloorFitFilter 平滑後的（a, b）。"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path("/media/ee303/1tb/slam_demo"); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "depth"))
from drive.depth_safety import Geometry, floor_fit, FloorFitFilter
from distill.student import StudentDepth
from da3_model import load_da3, predict_metric_depth
run = Path(sys.argv[1])
K = np.load(run / "tags_det.npz")["K"]
geo = Geometry.from_manifest(json.loads((run / "car/car.json").read_text()))
rgbs = np.load(run / "frames5_rgb.npy", mmap_mode="r")
stu = StudentDepth(ROOT / "outputs/distill/student_real/best.pt"); da3 = load_da3()
out = {}
for name, f in [("stu", lambda x: stu(x)), ("da3", lambda x: predict_metric_depth(da3, x, K, 378))]:
    D, fits, filt = [], [], []
    flt = FloorFitFilter()
    for x in rgbs:
        d = f(np.ascontiguousarray(x)).astype(np.float32)
        assert d.shape == x.shape[:2], d.shape
        fit = floor_fit(d, geo)
        fits.append(fit if fit else (np.nan, np.nan)); filt.append(flt.update(fit))
        D.append(d[::4, ::4].astype(np.float16))
    out[name + "_depth"] = np.stack(D); out[name + "_fit"] = np.array(fits); out[name + "_filt"] = np.array(filt)
    print(name, "done", len(D), "fit ok", np.isfinite(out[name + "_fit"][:, 0]).mean())
np.savez(run / "depth_all.npz", **out)
