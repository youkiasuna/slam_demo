"""occupancy grid 評估：和真值地圖比較。

  known_ratio        真值房間內（含牆）被觀測到（非 unknown）的比例
  occ_iou            occupied 的 IoU（嚴格，逐格）
  occ_precision_tol  預測 occupied 中，距真值 occupied ≤ tol 格的比例
  occ_recall_tol     真值 occupied 中「已被觀測到的區域」裡，距預測 occupied ≤ tol 格的比例
  false_free_rate    預測 free 中，其實是真值 occupied 的比例（安全性：越低越好）
  free_precision     預測 free 中，真值也是 free 的比例
"""

from __future__ import annotations

import numpy as np

from mapping.occupancy import FREE, OCCUPIED, UNKNOWN


def dilate(mask: np.ndarray, cells: int) -> np.ndarray:
    out = mask.copy()
    for _ in range(cells):
        grown = out.copy()
        grown[1:, :] |= out[:-1, :]
        grown[:-1, :] |= out[1:, :]
        grown[:, 1:] |= out[:, :-1]
        grown[:, :-1] |= out[:, 1:]
        out = grown
    return out


def evaluate(pred: np.ndarray, gt: np.ndarray, tol_cells: int = 1) -> dict:
    region = gt != UNKNOWN
    p_occ, p_free, p_known = pred == OCCUPIED, pred == FREE, pred != UNKNOWN
    g_occ, g_free = gt == OCCUPIED, gt == FREE
    p_occ_r, p_free_r = p_occ & region, p_free & region
    union = (p_occ_r | g_occ).sum()
    observed_gt_occ = g_occ & dilate(p_known, tol_cells)
    return {
        "known_ratio": float((p_known & region).sum() / region.sum()),
        "occ_iou": float((p_occ_r & g_occ).sum() / union) if union else 0.0,
        "occ_precision_tol": float((p_occ_r & dilate(g_occ, tol_cells)).sum() / max(1, p_occ_r.sum())),
        "occ_recall_tol": float((observed_gt_occ & dilate(p_occ, tol_cells)).sum() / max(1, observed_gt_occ.sum())),
        "false_free_rate": float((p_free_r & g_occ).sum() / max(1, p_free_r.sum())),
        "free_precision": float((p_free_r & g_free).sum() / max(1, p_free_r.sum())),
        "pred_occupied_cells": int(p_occ_r.sum()),
        "pred_free_cells": int(p_free_r.sum()),
        "tolerance_cells": tol_cells,
    }
