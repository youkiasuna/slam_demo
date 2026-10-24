"""蒸餾後的學生深度模型推論（離線 predict 與即時深度節點共用）。"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import EPS, MAX_D, MIN_D, build_model, load_config, normalize  # noqa: E402


class StudentDepth:
    """RGB（uint8，H×W×3）→ 公尺深度（float32，原解析度；超出 0.1–20 m 設為 0）。"""

    def __init__(self, ckpt: Path, device: str = "cuda") -> None:
        cfg = load_config(Path(ckpt))
        self.hw = tuple(cfg["hw"])
        self.device = torch.device(device)
        self.model = build_model(cfg["model"], Path(ckpt)).to(self.device).eval()

    @torch.no_grad()
    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        x = cv2.resize(rgb, self.hw[::-1], interpolation=cv2.INTER_AREA)
        x = normalize(torch.from_numpy(x).permute(2, 0, 1)[None].to(self.device))
        with torch.autocast(self.device.type, dtype=torch.float16):
            inv = self.model(pixel_values=x).predicted_depth.float()
        depth = (1.0 / (inv[0] + EPS)).cpu().numpy()
        depth[(depth < MIN_D) | (depth > MAX_D)] = 0     # 太遠（天空、走廊盡頭）視為無效，與老師一致
        return cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST)
