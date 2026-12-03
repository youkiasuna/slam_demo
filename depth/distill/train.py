"""單目深度蒸餾：DA3 Metric Large（老師）→ Depth-Anything-V2-Small（學生，約 1/10 參數）。

學生原本輸出相對反深度，這裡讓它學老師的公尺反深度（depth = 1 / 輸出），保留預訓練的意義。
損失：尺度不變 log 誤差（SILog，λ = 0.85，保留 15% 的絕對尺度項）。部署時仍用 VIO 特徵點校正尺度，
所以重點是相對結構要準；絕對尺度只要大致對。

不使用 Gazebo 真值深度訓練（實機沒有真值；到了實機用手機錄影讓老師標註即可重跑同一流程）。
真值只用在最後的測試（seed 42，不在訓練資料內）。

  pixi run -e depth python depth/distill/train.py train --out outputs/distill/student_v2s
  pixi run -e depth python depth/distill/train.py predict --ckpt <dir>/best.pt --frames <影格資料夾> --out <npy 資料夾>
  pixi run -e depth python depth/distill/train.py bench --ckpt <dir>/best.pt

--phone-aug P：每張以機率 P 換成手機式劣化（JPEG、動態模糊、雜訊、gamma，phone_aug.py，更新紀錄 061）。

閉環中的純相機基準也要用 GPU：訓練每 20 步檢查一次，有 live_depth_node 在跑就暫停，避免影響量測。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import phone_aug

ROOT = Path(__file__).resolve().parents[2]
STUDENTS = {"small": "depth-anything/Depth-Anything-V2-Small-hf", "base": "depth-anything/Depth-Anything-V2-Base-hf"}
DEFAULT_HW = (294, 392)        # 14 的倍數、4:3
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
MIN_D, MAX_D, EPS = 0.1, 20.0, 1e-2


def other_gpu_user() -> bool:
    """閉環的即時深度節點在跑嗎（讀 /proc，不用 pgrep -f，避免比對到自己）。"""
    me = os.getpid()
    for d in Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) == me:
            continue
        try:
            cmd = (d / "cmdline").read_bytes()
        except OSError:
            continue
        if b"live_depth_node.py" in cmd:
            return True
    return False


def load_config(ckpt: Path | None) -> dict:
    """訓練時存在 checkpoint 旁的設定（模型大小、輸入解析度）；舊的 checkpoint 沒有就用預設。"""
    cfg = {"model": "small", "hw": list(DEFAULT_HW)}
    ckpt = ckpt.resolve() if ckpt is not None else None    # 可能是指向某次訓練的符號連結
    if ckpt is not None and (ckpt.parent / "config.json").exists():
        cfg.update(json.loads((ckpt.parent / "config.json").read_text()))
    return cfg


def cache_dir(teacher_dirs: list[Path], hw: tuple[int, int]) -> Path:
    return ROOT / "outputs/distill/cache" / f"{'_'.join(d.name.split('_')[0] for d in teacher_dirs)}_{teacher_dirs[0].parent.name}_{hw[0]}x{hw[1]}"


def load_split(frame_dirs: list[Path], teacher_dirs: list[Path], hw: tuple[int, int], device) -> tuple[torch.Tensor, torch.Tensor]:
    """讀影格與老師深度並縮到訓練解析度。第一次解碼後存成快取，之後直接讀（解碼 4000 張 PNG 很吃 CPU，會拖慢同時跑的模擬）。"""
    cache = cache_dir(teacher_dirs, hw)
    if (cache / "x.npy").exists():
        x, y = np.load(cache / "x.npy"), np.load(cache / "y.npy")
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
    imgs, deps = [], []
    for fdir, tdir in zip(frame_dirs, teacher_dirs):
        for png in sorted(fdir.glob("*.png")):
            npy = tdir / f"{png.stem}.npy"
            if not npy.exists():
                continue
            rgb = cv2.cvtColor(cv2.imread(str(png)), cv2.COLOR_BGR2RGB)
            imgs.append(cv2.resize(rgb, hw[::-1], interpolation=cv2.INTER_AREA))
            d = np.load(npy).astype(np.float32)
            deps.append(cv2.resize(d, hw[::-1], interpolation=cv2.INTER_NEAREST).astype(np.float16))
    x = np.ascontiguousarray(np.stack(imgs).transpose(0, 3, 1, 2))    # uint8
    y = np.stack(deps)                                                # float16 公尺
    cache.mkdir(parents=True, exist_ok=True)
    np.save(cache / "x.npy", x)
    np.save(cache / "y.npy", y)
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def normalize(x_uint8: torch.Tensor) -> torch.Tensor:
    x = x_uint8.float() / 255.0
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def silog(pred_inv: torch.Tensor, target: torch.Tensor, lam: float = 0.85) -> torch.Tensor:
    mask = (target > MIN_D) & (target < MAX_D)
    g = (-torch.log(pred_inv.float() + EPS) - torch.log(target.float().clamp(min=MIN_D)))[mask]
    return 10.0 * torch.sqrt((g ** 2).mean() - lam * g.mean() ** 2 + 1e-8)


def silog_batch_scale(pred_inv: torch.Tensor, target: torch.Tensor, alpha: float = 0.15) -> torch.Tensor:
    """結構逐張完全尺度不變（λ = 1），尺度只約束整個 batch 的平均。

    老師（DA3）每張的公尺尺度不穩（用 VIO 擬合的係數 p10–p90 約 0.52–1.01），λ < 1 的 SILog 會讓學生連這個逐張雜訊一起學；
    λ = 1 則尺度完全沒約束（原始輸出約真值的 1/10，近處被當成 < 0.1 m 的無效值）。
    這裡把尺度項換成 batch 內各張 log 誤差平均值的平均：逐張的尺度雜訊在 batch 內平均掉，整體尺度仍跟老師一致。
    """
    mask = (target > MIN_D) & (target < MAX_D)
    g = -torch.log(pred_inv.float() + EPS) - torch.log(target.float().clamp(min=MIN_D))
    m = mask.float()
    n = m.sum(dim=(1, 2)).clamp(min=1)
    mean_i = (g * m).sum(dim=(1, 2)) / n
    var_i = ((g - mean_i[:, None, None]) ** 2 * m).sum(dim=(1, 2)) / n
    return 10.0 * torch.sqrt(var_i.mean() + alpha * mean_i.mean() ** 2 + 1e-8)


def absrel(pred_inv: torch.Tensor, target: torch.Tensor) -> float:
    mask = (target > MIN_D) & (target < MAX_D)
    pred = 1.0 / (pred_inv.float() + EPS)
    return float((torch.abs(pred - target.float()) / target.float())[mask].mean())


def build_model(name: str, ckpt: Path | None = None):
    from transformers import AutoModelForDepthEstimation
    model = AutoModelForDepthEstimation.from_pretrained(STUDENTS[name])
    if ckpt is not None:
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return model


def train(args) -> int:
    dev = torch.device("cuda")
    torch.manual_seed(args.seed)
    teacher_root, frame_root = ROOT / args.teacher, ROOT / "outputs/distill/frames"
    runs = sorted(p.name for p in teacher_root.iterdir() if (p / ".done").exists())
    print("訓練錄影：", runs, "老師：", args.teacher)
    hw = tuple(args.hw)
    # 先放 CPU、在 CPU 上切訓練 / 驗證再搬上 GPU：整份放上 GPU 後再切會同時有兩份
    # （080：加 12-02 實車 3578 張後整份約 12 GB，切的時候要 24 GB 以上，CUDA out of memory）
    x, y = load_split([frame_root / r for r in runs], [teacher_root / r for r in runs], hw, torch.device("cpu"))
    n = len(x)
    # 每 10 張取 1 張當驗證（與老師比較，用來選模型；真值測試只在最後做一次）
    val = torch.arange(n) % 10 == 0
    xt, yt, xv, yv = x[~val].to(dev), y[~val].to(dev), x[val].to(dev), y[val].to(dev)
    if args.phone_aug > 0:
        # 每張事先壓一份 JPEG（CPU 做一次、存快取），訓練時以機率 phone_aug 換成這份再加模糊、雜訊（驗證集保持乾淨，和之前可比）
        jcache = cache_dir([teacher_root / r for r in runs], hw) / "x_jpeg.npy"
        if not jcache.exists():
            np.save(jcache, phone_aug.jpeg_copies(x.cpu().numpy(), np.random.default_rng(0)))
        # 留在 CPU（pinned），每批再搬：整份放上 GPU 會超過 24 GB
        xjt = torch.from_numpy(np.load(jcache)[~val.cpu().numpy()]).pin_memory()
    del x, y   # 切出訓練 / 驗證後原本那份不再用（約 5 GB）
    print(f"訓練 {len(xt)} 張、驗證 {len(xv)} 張，GPU 已用 {torch.cuda.memory_allocated() / 1e9:.1f} GB")
    model = build_model(args.model).to(dev)
    backbone = [p for n_, p in model.named_parameters() if n_.startswith("backbone")]
    rest = [p for n_, p in model.named_parameters() if not n_.startswith("backbone")]
    opt = torch.optim.AdamW([{"params": backbone, "lr": args.lr * 0.1}, {"params": rest, "lr": args.lr}], weight_decay=0.01)
    steps_per_epoch = len(xt) // args.batch
    total = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"model": args.model, "hw": list(hw), "teacher": args.teacher}) + "\n")
    history, best, step, paused_s = [], math.inf, 0, 0.0
    t_start = time.time()
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(len(xt), device=dev)
        for b in range(steps_per_epoch):
            if step % 20 == 0 and other_gpu_user():
                print(f"閉環的即時深度節點在跑，暫停訓練（第 {step} 步）", flush=True)
                t0 = time.time()
                while other_gpu_user():
                    time.sleep(30)
                paused_s += time.time() - t0
                print(f"繼續訓練（暫停 {time.time() - t0:.0f} s）", flush=True)
            idx = perm[b * args.batch:(b + 1) * args.batch]
            xb, yb = xt[idx], yt[idx]
            if args.phone_aug > 0:
                use_j = (torch.rand(len(idx), device=dev) < args.phone_aug).view(-1, 1, 1, 1)
                xb = torch.where(use_j, xjt[idx.cpu()].to(dev, non_blocking=True), xb)
            if torch.rand(1).item() < 0.5:   # 左右翻轉
                xb, yb = xb.flip(-1), yb.flip(-1)
            if args.phone_aug > 0:
                x01 = phone_aug.degrade_batch(xb.float() / 255.0, args.phone_aug)
                xb = (x01 - MEAN.to(dev)) / STD.to(dev)
            else:
                xb = normalize(xb)
            # 亮度、對比擾動（每張不同）
            gain = 1 + 0.2 * (torch.rand(len(xb), 1, 1, 1, device=dev) - 0.5)
            bias = 0.2 * (torch.rand(len(xb), 1, 1, 1, device=dev) - 0.5)
            xb = xb * gain + bias
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(pixel_values=xb).predicted_depth
            loss = silog_batch_scale(pred, yb) if args.batch_scale else silog(pred, yb, args.lam)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
        model.eval()
        losses, rels = [], []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for b in range(0, len(xv), args.batch):
                pred = model(pixel_values=normalize(xv[b:b + args.batch])).predicted_depth
                losses.append(float(silog(pred, yv[b:b + args.batch], args.lam)))   # 驗證一律用逐張 SILog，各組可比
                rels.append(absrel(pred, yv[b:b + args.batch]))
        rec = {"epoch": epoch + 1, "step": step, "val_silog": float(np.mean(losses)), "val_absrel_vs_teacher": float(np.mean(rels)),
               "train_loss_last": float(loss), "elapsed_min": round((time.time() - t_start) / 60, 1),
               "paused_min": round(paused_s / 60, 1)}
        history.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        if rec["val_silog"] < best:
            best = rec["val_silog"]
            torch.save(model.state_dict(), out / "best.pt")
        (out / "history.json").write_text(json.dumps({"args": vars(args), "history": history}, indent=1) + "\n")
    torch.save(model.state_dict(), out / "last.pt")
    print(f"完成：最佳驗證 SILog {best:.3f}，存在 {out / 'best.pt'}")
    return 0


def predict(args) -> int:
    from student import StudentDepth
    model = StudentDepth(Path(args.ckpt))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frames = sorted(Path(args.frames).glob("*.png"))
    for png in frames:
        rgb = cv2.cvtColor(cv2.imread(str(png)), cv2.COLOR_BGR2RGB)
        np.save(out / f"{png.stem}.npy", model(rgb).astype(np.float16))
    print(f"{len(frames)} 張 → {out}")
    return 0


@torch.no_grad()
def bench(args) -> int:
    dev = torch.device("cuda")
    ckpt = Path(args.ckpt) if args.ckpt else None
    cfg = load_config(ckpt)
    if args.model:
        cfg["model"] = args.model
    if args.hw:
        cfg["hw"] = args.hw
    model = build_model(cfg["model"], ckpt).to(dev).eval()
    x = torch.randn(1, 3, *cfg["hw"], device=dev)
    times = []
    for i in range(120):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16):
            model(pixel_values=x)
        torch.cuda.synchronize()
        if i >= 20:
            times.append(time.perf_counter() - t0)
    params = sum(p.numel() for p in model.parameters())
    print(json.dumps({"model": STUDENTS[cfg["model"]], "params_M": round(params / 1e6, 1), "input_hw": cfg["hw"],
                      "latency_ms_median": round(1e3 * float(np.median(times)), 1),
                      "peak_mem_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2)}))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--lr", type=float, default=5e-5, help="頭部學習率；backbone 用 1/10")
    t.add_argument("--model", choices=sorted(STUDENTS), default="small")
    t.add_argument("--hw", type=int, nargs=2, default=list(DEFAULT_HW), help="訓練與推論的輸入高、寬（14 的倍數）")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--lam", type=float, default=0.85, help="SILog 的 λ；1 = 完全尺度不變")
    t.add_argument("--batch-scale", action="store_true", help="結構逐張尺度不變、尺度只約束 batch 平均（見 silog_batch_scale）")
    t.add_argument("--teacher", default="outputs/distill/teacher", help="老師深度的資料夾（相對專案根目錄）")
    t.add_argument("--phone-aug", type=float, default=0.0, help="手機式劣化的機率（0 = 關，更新紀錄 061）")
    p = sub.add_parser("predict")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--frames", required=True)
    p.add_argument("--out", required=True)
    b = sub.add_parser("bench")
    b.add_argument("--ckpt", default=None)
    b.add_argument("--model", choices=sorted(STUDENTS), default=None)
    b.add_argument("--hw", type=int, nargs=2, default=None)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    return {"train": train, "predict": predict, "bench": bench}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
