"""用 DA3 Metric Large 對資料夾裡的影格逐張預測公尺深度，存成 <ns>.npy（float16）。

需要有 depth_anything_3 套件與 CUDA 的環境；目前沿用舊專案的
/media/ee303/1tb/lingbot_map/outputs/envs/da3-metric、官方程式碼 outputs/vendor/depth-anything-3、
權重 outputs/models/da3metric-large。
DA3 Metric 輸出的是「標準焦距 300 px」下的深度，依官方做法乘上 mean(fx, fy)/300 換成公尺。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True, help="取相機內參")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("/media/ee303/1tb/lingbot_map/outputs/models/da3metric-large"))
    parser.add_argument("--official-code", type=Path,
                        default=Path("/media/ee303/1tb/lingbot_map/outputs/vendor/depth-anything-3"))
    parser.add_argument("--process-res", type=int, default=504)
    args = parser.parse_args()

    import os
    import sys
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.path.insert(0, str(args.official_code / "src"))
    import torch
    from depth_anything_3.api import DepthAnything3

    cam = json.loads(args.manifest.read_text(encoding="utf-8"))["camera"]
    k = np.array([[cam["fx"], 0, cam["cx"]], [0, cam["fy"], cam["cy"]], [0, 0, 1]], dtype=np.float32)
    model = DepthAnything3.from_pretrained(str(args.checkpoint)).to("cuda").eval()
    args.out.mkdir(parents=True, exist_ok=True)
    frames = sorted(args.frames.glob("*.png"))
    times = []
    for path in frames:
        bgr = cv2.imread(str(path))
        rgb = np.ascontiguousarray(bgr[..., ::-1])
        h, w = rgb.shape[:2]
        t0 = time.perf_counter()
        with torch.inference_mode():
            pred = model.inference([rgb], intrinsics=k[None], extrinsics=None, align_to_input_ext_scale=False,
                                   process_res=args.process_res, process_res_method="upper_bound_resize")
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        raw = np.asarray(pred.depth)[0]
        sx, sy = raw.shape[1] / w, raw.shape[0] / h
        metric = raw * ((k[0, 0] * sx + k[1, 1] * sy) / 600.0)
        if pred.sky is not None:
            metric[np.asarray(pred.sky)[0] >= 0.3] = 0
        metric[~np.isfinite(metric) | (metric <= 0)] = 0
        depth = cv2.resize(metric.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
        np.save(args.out / f"{path.stem}.npy", depth.astype(np.float16))
    t = np.array(times[1:] or times)
    summary = {"frames": len(frames), "infer_ms_p50": float(1000 * np.median(t)), "infer_ms_p95": float(1000 * np.percentile(t, 95)),
               "process_res": args.process_res, "checkpoint": str(args.checkpoint)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
