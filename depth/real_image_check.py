"""真實照片上的單目深度檢查：DA3 vs 舊專案 LingBot-MAP 重建的深度（當作參考，尺度未驗證）。

因為參考深度的公尺尺度沒有驗證，只做尺度無關的比較：
  每張以中位數對齊尺度後的 AbsRel（形狀是否正確）、
  每張的尺度係數分布（係數越穩定，用 VIO 逐幀校正越可靠）。
只用 LingBot 信心值前 50% 的像素。在 pixi depth 環境執行。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from da3_model import load_da3, predict_metric_depth  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path,
                        default=Path("/media/ee303/1tb/lingbot_map/outputs/scenes/scene_20260818/mapping/predictions.npz"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--process-res", type=int, default=504)
    parser.add_argument("--model", choices=("da3", "dav2_large"), default="da3",
                        help="dav2_large 輸出相對反深度，以 affine（反深度）對齊參考深度後比較")
    args = parser.parse_args()
    data = np.load(args.predictions, allow_pickle=True)
    if args.model == "da3":
        model = load_da3()
    else:
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        name = "depth-anything/Depth-Anything-V2-Large-hf"
        processor = AutoImageProcessor.from_pretrained(name)
        model = AutoModelForDepthEstimation.from_pretrained(name).to("cuda").eval()
    rows = []
    for i, path in enumerate(data["frame_paths"]):
        ref = data["depth"][i, ..., 0].astype(np.float64)
        conf = data["depth_conf"][i]
        k = data["intrinsic"][i].astype(np.float64)
        h, w = ref.shape
        rgb = cv2.cvtColor(cv2.resize(cv2.imread(str(path)), (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        if args.model == "da3":
            pred = predict_metric_depth(model, rgb, k, args.process_res).astype(np.float64)
        else:
            with torch.inference_mode():
                out = model(**processor(images=rgb, return_tensors="pt").to("cuda")).predicted_depth
            disp = torch.nn.functional.interpolate(out[:, None], size=(h, w), mode="bilinear")[0, 0].cpu().numpy()
            m0 = (conf >= np.percentile(conf, 50)) & (ref > 0)
            a, b = np.polyfit(disp[m0], 1.0 / ref[m0], 1)     # 反深度 affine 對齊
            inv = a * disp + b
            pred = np.where(inv > 1e-6, 1.0 / np.maximum(inv, 1e-6), 0.0)
        mask = (conf >= np.percentile(conf, 50)) & (ref > 0) & (pred > 0) & np.isfinite(ref)
        r, p = ref[mask], pred[mask]
        scale = float(np.median(r / p))
        abs_rel = float(np.mean(np.abs(p * scale - r) / r))
        delta1 = float(np.mean(np.maximum(p * scale / r, r / (p * scale)) < 1.25))
        rows.append({"frame": Path(str(path)).name, "scale_ref_over_da3": scale, "abs_rel_scaled": abs_rel,
                     "delta1_scaled": delta1, "pixels": int(mask.sum())})
    scales = np.array([r["scale_ref_over_da3"] for r in rows])
    summary = {
        "model": args.model,
        "frames": len(rows),
        "abs_rel_scaled_median": float(np.median([r["abs_rel_scaled"] for r in rows])),
        "delta1_scaled_median": float(np.median([r["delta1_scaled"] for r in rows])),
        "scale_median": float(np.median(scales)),
        "scale_cv": float(np.std(scales) / np.mean(scales)),   # 變異係數：越小表示各張尺度越一致
        "scale_p10_p90": [float(np.percentile(scales, 10)), float(np.percentile(scales, 90))],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "frames": rows}, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
