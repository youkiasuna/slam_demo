"""蒸餾損失與設定讀取。需要 PyTorch，在 depth 環境跑：pixi run -e depth python -m pytest -q tests/test_distill.py"""

import json
import sys
from pathlib import Path

import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "depth" / "distill"))
from train import DEFAULT_HW, EPS, load_config, silog, silog_batch_scale  # noqa: E402


def depth_maps(n=4):
    g = torch.Generator().manual_seed(0)
    return torch.rand(n, 12, 16, generator=g) * 3 + 0.5


def as_pred(depth):
    return 1.0 / depth - EPS          # 學生輸出反深度，depth = 1 / (out + EPS)


def test_perfect_prediction_has_zero_loss():
    t = depth_maps()
    assert float(silog(as_pred(t), t)) < 0.01
    assert float(silog_batch_scale(as_pred(t), t)) < 0.01


def test_batch_scale_ignores_per_image_scale_noise_but_not_global_scale():
    t = depth_maps()
    s = torch.tensor([0.8, 1.25, 0.8, 1.25])[:, None, None]       # 每張尺度不同，batch 的 log 平均為 0
    noisy = as_pred(t * s)
    assert float(silog_batch_scale(noisy, t)) < 0.05
    assert float(silog(noisy, t)) > 1.0                            # λ = 0.85 的 SILog 會懲罰逐張尺度
    assert float(silog_batch_scale(as_pred(t * 2), t)) > 1.0       # 整體尺度錯仍然要懲罰


def test_structure_error_is_penalized():
    t = depth_maps()
    bent = t.clone()
    bent[:, :, :8] *= 1.5                                          # 左半邊遠了 1.5 倍
    assert float(silog_batch_scale(as_pred(bent), t)) > 1.0


def test_invalid_target_pixels_are_ignored():
    t = depth_maps()
    pred = as_pred(t).clone()
    t2 = t.clone()
    t2[:, 0, :] = 0                                                # 老師無效（0）
    pred[:, 0, :] = 5.0                                            # 該處預測亂掉也不影響
    assert float(silog_batch_scale(pred, t2)) < 0.01


def test_load_config_follows_symlink(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "best.pt").write_bytes(b"")
    (run / "config.json").write_text(json.dumps({"model": "base", "hw": [392, 518]}))
    sel = tmp_path / "selected"
    sel.mkdir()
    (sel / "best.pt").symlink_to(run / "best.pt")
    assert load_config(sel / "best.pt") == {"model": "base", "hw": [392, 518]}
    assert load_config(None) == {"model": "small", "hw": list(DEFAULT_HW)}


def test_phone_aug_kernel_and_batch():
    """手機式劣化（061）：模糊核總和 1、方向對；機率 0 不動影像；機率 1 改變影像但形狀與範圍不變；測試劣化固定。"""
    import numpy as np
    import phone_aug as pa
    k = pa.line_kernel(5.0, 0.0, 7)
    assert abs(k.sum() - 1) < 1e-6 and k[3].sum() > 0.99          # 水平拖影只在中間那一列
    x = torch.rand(4, 3, 20, 28)
    assert torch.equal(pa.degrade_batch(x, 0.0), x)
    y = pa.degrade_batch(x, 1.0)
    assert y.shape == x.shape and float(y.min()) >= 0 and float(y.max()) <= 1 and not torch.allclose(y, x)
    img = (np.random.default_rng(0).random((48, 64, 3)) * 255).astype(np.uint8)
    a = pa.degrade_image(img, np.random.default_rng(7))
    assert a.shape == img.shape and np.array_equal(a, pa.degrade_image(img, np.random.default_rng(7)))
