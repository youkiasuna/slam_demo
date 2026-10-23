"""用 Depth Anything V2（transformers）對資料夾裡的影格預測相對反深度（視差），存成 <ns>.npy（float16）。

輸出沒有尺度也沒有偏移（affine-invariant inverse depth），要配合 tools/rescale_depth.py --mode inverse_affine
用 VIO 特徵點擬合 1/z = a·視差 + b 才能變成公尺深度。在 pixi depth 環境執行：
  pixi run -e depth python depth/predict_depth_dav2.py --frames <dir> --out <dir>
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="depth-anything/Depth-Anything-V2-Small-hf")
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    processor = AutoImageProcessor.from_pretrained(args.model)
    model = AutoModelForDepthEstimation.from_pretrained(args.model, torch_dtype=torch.float16).to("cuda").eval()
    args.out.mkdir(parents=True, exist_ok=True)
    frames = sorted(args.frames.glob("*.png"))
    times = []
    for start in range(0, len(frames), args.batch):
        batch = frames[start:start + args.batch]
        images = [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in batch]
        h, w = images[0].shape[:2]
        t0 = time.perf_counter()
        inputs = processor(images=images, return_tensors="pt").to("cuda", torch.float16)
        with torch.inference_mode():
            pred = model(**inputs).predicted_depth          # (B, h', w')，相對視差
        pred = torch.nn.functional.interpolate(pred[:, None].float(), size=(h, w), mode="bilinear",
                                               align_corners=False)[:, 0]
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) / len(batch))
        for path, disp in zip(batch, pred.cpu().numpy()):
            np.save(args.out / f"{path.stem}.npy", disp.astype(np.float16))
    summary = {"frames": len(frames), "model": args.model, "batch": args.batch,
               "ms_per_frame_p50": float(1000 * np.median(times[1:] or times)), "output": "relative_disparity"}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
