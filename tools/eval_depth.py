"""預測深度 vs Gazebo 真值深度：AbsRel、RMSE、δ<1.25，並依距離分段（近距離對避障最重要）。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bag_utils import read_messages

BINS = [(0.0, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 30.0)]


def to_ns(msg) -> int:
    return msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec


def metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    if len(gt) == 0:
        return {"pixels": 0}
    ratio = np.maximum(pred / gt, gt / pred)
    return {"pixels": int(len(gt)), "abs_rel": float(np.mean(np.abs(pred - gt) / gt)),
            "rmse_m": float(np.sqrt(np.mean((pred - gt) ** 2))), "delta1": float(np.mean(ratio < 1.25)),
            "bias_m": float(np.mean(pred - gt))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag", type=Path, required=True)
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=4, help="每隔幾個像素取一點")
    args = parser.parse_args()
    preds, gts = [], []
    for _, msg in read_messages(args.bag, ["/sim/depth"]):
        path = args.pred_dir / f"{to_ns(msg)}.npy"
        if not path.exists():
            continue
        gt = np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.step // 4)[:, : msg.width]
        pred = np.load(path).astype(np.float32)
        s = args.stride
        g, p = gt[::s, ::s].ravel(), pred[::s, ::s].ravel()
        ok = np.isfinite(g) & (g > 0.1) & (g < 30) & (p > 0)
        gts.append(g[ok])
        preds.append(p[ok])
    gt, pred = np.concatenate(gts), np.concatenate(preds)
    report = {"frames": len(gts), "all": metrics(pred, gt),
              "by_range_m": {f"{lo}-{hi}": metrics(pred[(gt >= lo) & (gt < hi)], gt[(gt >= lo) & (gt < hi)])
                             for lo, hi in BINS}}
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
