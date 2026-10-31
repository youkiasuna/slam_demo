"""手機影像的劣化（更新紀錄 061）：訓練時的資料增強與測試用的固定劣化共用同一組模型。

模擬的影格是乾淨的；實車的影像經過：
- 動態模糊：室內曝光約 20 ms，車子轉 0.8 rad/s 時影像橫向拖 0.016 rad × fx 468 ≈ 7 px（640 寬）；
- 感光雜訊：室內 ISO 高；
- 曝光 / 白平衡變化：手機自動曝光；
- JPEG：phone/static/index.html 用 canvas.toBlob(..., "image/jpeg", 0.85) 編碼。
"""

from __future__ import annotations

import math

import cv2
import numpy as np

BLUR_MAX_PX = 9.0          # 640 寬時的最長拖影
BLUR_MAX_ANGLE = math.radians(20)   # 拖影方向：大多是轉彎造成的橫向
NOISE_MAX = 4.0 / 255
JPEG_Q = (60, 95)


def line_kernel(length: float, angle: float, size: int) -> np.ndarray:
    """長度 length 像素、方向 angle 的線狀模糊核（size × size，總和 1）。"""
    k = np.zeros((size, size), np.float32)
    c = (size - 1) / 2
    n = max(2, int(math.ceil(length * 4)))
    for s in np.linspace(-length / 2, length / 2, n):
        x, y = c + s * math.cos(angle), c + s * math.sin(angle)
        x0, y0 = int(math.floor(x)), int(math.floor(y))
        fx, fy = x - x0, y - y0
        for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            if 0 <= x0 + dx < size and 0 <= y0 + dy < size:
                k[y0 + dy, x0 + dx] += w
    return k / k.sum()


def jpeg(rgb: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    assert ok
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def degrade_image(rgb: np.ndarray, rng: np.random.Generator, jpeg_q: int = 85) -> np.ndarray:
    """測試用（原解析度 uint8 RGB）：模糊 3–9 px、雜訊 σ 2.5、曝光 ±15%、JPEG 0.85，順序同實車（感光 → 編碼）。"""
    scale = rgb.shape[1] / 640
    length = rng.uniform(3.0, BLUR_MAX_PX) * scale
    angle = rng.uniform(-BLUR_MAX_ANGLE, BLUR_MAX_ANGLE)
    size = int(math.ceil(length)) | 1
    img = cv2.filter2D(rgb.astype(np.float32) / 255, -1, line_kernel(length, angle, size + 2), borderType=cv2.BORDER_REFLECT)
    img = img * rng.uniform(0.85, 1.15) + rng.normal(0, 2.5 / 255, img.shape).astype(np.float32)
    return jpeg((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8), jpeg_q)


def jpeg_copies(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """訓練快取（N×3×H×W uint8）每張各壓一次 JPEG，品質在 JPEG_Q 之間隨機。"""
    out = np.empty_like(x)
    for i in range(len(x)):
        out[i] = jpeg(x[i].transpose(1, 2, 0), rng.integers(*JPEG_Q, endpoint=True)).transpose(2, 0, 1)
    return out


def degrade_batch(x01: torch.Tensor, prob: float, width_ref: int = 640) -> torch.Tensor:
    """訓練用（GPU，B×3×H×W、0–1）：每張以機率 prob 加動態模糊、雜訊、gamma；長度依寬度從 640 換算。
    torch 在這裡才載入：tools/camera_degrade.py 在沒有 PyTorch 的 default 環境也用這個檔案。"""
    import torch
    import torch.nn.functional as F
    b, _, _, w = x01.shape
    pick = torch.rand(b, device=x01.device) < prob
    if not bool(pick.any()):
        return x01
    scale = w / width_ref
    size = int(math.ceil(BLUR_MAX_PX * scale)) | 1
    size += 2
    kernels = torch.zeros(b, 1, size, size, device=x01.device)
    center = torch.zeros(size, size)
    center[size // 2, size // 2] = 1
    for i in range(b):
        if pick[i]:
            length = float(torch.empty(1).uniform_(1.0, BLUR_MAX_PX)) * scale
            angle = float(torch.empty(1).uniform_(-BLUR_MAX_ANGLE, BLUR_MAX_ANGLE))
            kernels[i, 0] = torch.from_numpy(line_kernel(length, angle, size))
        else:
            kernels[i, 0] = center
    k = kernels.repeat_interleave(3, dim=0)                                    # 每張 3 個通道用同一個核
    pad = size // 2
    y = F.conv2d(F.pad(x01.reshape(1, b * 3, *x01.shape[2:]), (pad,) * 4, mode="reflect"), k, groups=b * 3)
    y = y.reshape_as(x01)
    m = pick.view(b, 1, 1, 1).float()
    gamma = torch.exp(torch.empty(b, 1, 1, 1, device=x01.device).uniform_(-0.2, 0.2))
    sigma = torch.rand(b, 1, 1, 1, device=x01.device) * NOISE_MAX
    y = y.clamp(0, 1) ** gamma + torch.randn_like(y) * sigma
    return (m * y + (1 - m) * x01).clamp(0, 1)


def main() -> int:
    """把一個影格資料夾整份劣化（每張用自己的檔名當種子，結果固定），給 eval_student.sh 的 FRAMES 用。"""
    import argparse
    import zlib
    from pathlib import Path
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jpeg-q", type=int, default=85)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pngs = sorted(args.frames.glob("*.png"))
    for png in pngs:
        rgb = cv2.cvtColor(cv2.imread(str(png)), cv2.COLOR_BGR2RGB)
        out = degrade_image(rgb, np.random.default_rng(zlib.crc32(png.stem.encode())), args.jpeg_q)
        cv2.imwrite(str(args.out / png.name), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    print(f"{len(pngs)} 張 → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
