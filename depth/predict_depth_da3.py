"""用 DA3 Metric Large 對資料夾裡的影格逐張預測公尺深度，存成 <ns>.npy（float16）。

在 pixi depth 環境執行：
  pixi run -e depth python depth/predict_depth_da3.py --frames <dir> --manifest <world.json> --out <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from da3_model import DEFAULT_CHECKPOINT, DEFAULT_OFFICIAL_CODE, load_da3, predict_metric_depth  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True, help="取相機內參")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--official-code", type=Path, default=DEFAULT_OFFICIAL_CODE)
    parser.add_argument("--process-res", type=int, default=504)
    args = parser.parse_args()

    import torch
    cam = json.loads(args.manifest.read_text(encoding="utf-8"))["camera"]
    k = np.array([[cam["fx"], 0, cam["cx"]], [0, cam["fy"], cam["cy"]], [0, 0, 1]], dtype=np.float32)
    model = load_da3(args.checkpoint, args.official_code)
    args.out.mkdir(parents=True, exist_ok=True)
    frames = sorted(args.frames.glob("*.png"))
    times = []
    for path in frames:
        rgb = np.ascontiguousarray(cv2.imread(str(path))[..., ::-1])
        t0 = time.perf_counter()
        depth = predict_metric_depth(model, rgb, k, args.process_res)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        np.save(args.out / f"{path.stem}.npy", depth.astype(np.float16))
    t = np.array(times[1:] or times)
    summary = {"frames": len(frames), "infer_ms_p50": float(1000 * np.median(t)), "infer_ms_p95": float(1000 * np.percentile(t, 95)),
               "process_res": args.process_res, "checkpoint": str(args.checkpoint)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
