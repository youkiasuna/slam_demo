"""DA3 Metric Large 的載入與單張推論（離線預測與即時節點共用）。在 pixi depth 環境使用。

官方程式碼與權重目前從舊專案路徑讀取：
  程式碼 /media/ee303/1tb/lingbot_map/outputs/vendor/depth-anything-3
  權重   /media/ee303/1tb/lingbot_map/outputs/models/da3metric-large
DA3 Metric 輸出的是「標準焦距 300 px」下的深度，依官方做法乘上 mean(fx, fy)/300 換成公尺。
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import sys
import types
from pathlib import Path

import cv2
import numpy as np

DEFAULT_CHECKPOINT = Path("/media/ee303/1tb/lingbot_map/outputs/models/da3metric-large")
DEFAULT_OFFICIAL_CODE = Path("/media/ee303/1tb/lingbot_map/outputs/vendor/depth-anything-3")

# 官方 api.py 會一次 import 所有匯出功能（影片、點雲、3D Gaussian），推論用不到。
# 這些套件沒有安裝，用空殼模組頂替，避免為了 import 而裝一堆大型套件。
EXPORT_ONLY_MODULES = ["moviepy", "moviepy.editor", "trimesh", "plyfile", "open3d", "pycolmap", "pillow_heif",
                       "imageio", "e3nn", "e3nn.o3"]


class _Placeholder:
    """空殼模組的任何屬性都回傳這個；只有真的執行匯出時才會被呼叫，那時就報錯。"""

    def __init__(self, *args, **kwargs):
        raise RuntimeError("這是為了 import 而放的空殼，不支援匯出功能")


class _StubModule(types.ModuleType):
    def __getattr__(self, attr):
        if attr.startswith("__"):
            raise AttributeError(attr)
        return _Placeholder


def stub_export_only_modules() -> None:
    # 先判斷哪些根套件真的沒安裝，再建空殼（否則先放入的空殼會讓 find_spec 誤以為已安裝）
    missing = {n.split(".")[0] for n in EXPORT_ONLY_MODULES if importlib.util.find_spec(n.split(".")[0]) is None}
    for name in EXPORT_ONLY_MODULES:
        if name.split(".")[0] in missing and name not in sys.modules:
            module = _StubModule(name)
            module.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=True)
            module.__path__ = []   # 標記成套件，子模組（如 moviepy.editor）才能 import
            sys.modules[name] = module


def load_da3(checkpoint: Path = DEFAULT_CHECKPOINT, official_code: Path = DEFAULT_OFFICIAL_CODE):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.path.insert(0, str(official_code / "src"))
    stub_export_only_modules()
    from depth_anything_3.api import DepthAnything3
    return DepthAnything3.from_pretrained(str(checkpoint)).to("cuda").eval()


def predict_metric_depth(model, rgb: np.ndarray, k: np.ndarray, process_res: int = 504) -> np.ndarray:
    """RGB（uint8, HxWx3）+ 內參 3x3 → 原解析度的公尺深度（float32，無效為 0）。"""
    import torch
    h, w = rgb.shape[:2]
    with torch.inference_mode():
        pred = model.inference([rgb], intrinsics=k.astype(np.float32)[None], extrinsics=None,
                               align_to_input_ext_scale=False, process_res=process_res,
                               process_res_method="upper_bound_resize")
    raw = np.asarray(pred.depth)[0]
    sx, sy = raw.shape[1] / w, raw.shape[0] / h
    metric = raw * ((k[0, 0] * sx + k[1, 1] * sy) / 600.0)
    if pred.sky is not None:
        metric[np.asarray(pred.sky)[0] >= 0.3] = 0
    metric[~np.isfinite(metric) | (metric <= 0)] = 0
    return cv2.resize(metric.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
