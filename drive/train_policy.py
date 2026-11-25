"""行為模仿：影像 → 轉向（左 / 直 / 右）的分類模型（更新紀錄 072）。資料由 drive/policy_data.py 產生。

模型：ResNet18（ImageNet 預訓練，讀 ~/.cache/torch/hub/checkpoints/resnet18-5c106cde.pth，不連網），最後一層換成 3 類。
增強：左右翻轉時標籤左右對調（資料變兩倍、左右轉平衡）、亮度 / 對比、部分模糊（開車時的動態模糊）。
損失：交叉熵，類別權重 = 1 / 頻率（直走通常最多）。依驗證集的平衡準確率（各類召回率平均）存最好的。
基準：全猜最多的那一類的準確率；平衡準確率的隨機基準是 1/3。

  pixi run -e depth python drive/train_policy.py --data outputs/policy/data --out outputs/policy/bc_v1
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
RESNET18 = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "resnet18-5c106cde.pth"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
FLIP = (2, 1, 0)


def load_resnet18_weights() -> dict:
    """舊版 torchvision 的權重檔是舊的 tar 格式，只能用 weights_only=False（會執行 pickle），
    所以先確認 SHA256 開頭和檔名裡的 8 碼相同（torchvision 下載時的檢查方式）再讀。"""
    import hashlib
    digest = hashlib.sha256(RESNET18.read_bytes()).hexdigest()
    expect = RESNET18.stem.split("-")[-1]
    if not digest.startswith(expect):
        raise RuntimeError(f"{RESNET18} 的 SHA256 {digest[:16]} 和檔名 {expect} 不符，不讀")
    return torch.load(RESNET18, map_location="cpu", weights_only=False)


def build_model(pretrained: bool = True, freeze: int = 0) -> nn.Module:
    """freeze：凍結前幾段（1 = conv1 + layer1、2 = 再加 layer2 …，074 調參用）。"""
    import torchvision
    m = torchvision.models.resnet18()
    if pretrained:
        m.load_state_dict(load_resnet18_weights())
    m.fc = nn.Linear(m.fc.in_features, 3)
    stages = [[m.conv1, m.bn1, m.layer1], [m.layer2], [m.layer3], [m.layer4]]
    for st in stages[:freeze]:
        for mod in st:
            for prm in mod.parameters():
                prm.requires_grad = False
    return m


def to_tensor(bgr: np.ndarray) -> torch.Tensor:
    rgb = bgr[..., ::-1].astype(np.float32) / 255.0
    return torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1).copy())


class FrameSet(torch.utils.data.Dataset):
    def __init__(self, data: Path, rows: list[dict], train: bool):
        self.data, self.rows, self.train = data, rows, train

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = cv2.imread(str(self.data / r["path"]))
        cls = int(r["cls"])
        if self.train:
            if random.random() < 0.5:
                img, cls = img[:, ::-1], FLIP[cls]
            a, b = random.uniform(0.7, 1.3), random.uniform(-25, 25)
            img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
            if random.random() < 0.3:
                k = random.choice((3, 5, 7))
                kern = np.zeros((k, k), np.float32)
                kern[k // 2, :] = 1.0 / k      # 水平動態模糊（轉彎時最明顯）
                img = cv2.filter2D(img, -1, kern)
        return to_tensor(img), cls


class SteerPolicy:
    """部署用：BGR 影像（任意大小）→ (類別, 三類機率)。"""

    def __init__(self, ckpt: Path, device: str = "cuda"):
        blob = torch.load(ckpt, map_location="cpu")
        self.size = tuple(blob["size"])
        self.model = build_model(pretrained=False)
        self.model.load_state_dict(blob["model"])
        self.device = torch.device(device)
        self.model.to(self.device).eval()

    @torch.no_grad()
    def __call__(self, bgr: np.ndarray) -> tuple[int, np.ndarray]:
        x = to_tensor(cv2.resize(bgr, self.size, interpolation=cv2.INTER_AREA))[None].to(self.device)
        p = torch.softmax(self.model(x), 1)[0].cpu().numpy()
        return int(p.argmax()), p


class GpuFrames:
    """--gpu-cache（074）：整份資料解碼一次放 GPU（uint8、RGB），增強（左右翻轉換標籤、亮度 / 對比、水平動態模糊）也在 GPU 上做。
    CPU 解 JPEG 是原本的瓶頸，同時跑離線 OpenVINS 時也會搶它的 CPU。模糊：每批隨機選一種核寬（3 / 5 / 7）給 30% 的張。"""

    def __init__(self, data: Path, rows: list[dict], device):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(4) as ex:
            imgs = list(ex.map(lambda r: cv2.imread(str(data / r["path"]))[..., ::-1], rows))
        self.x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).contiguous().to(device)
        self.y = torch.tensor([int(r["cls"]) for r in rows], device=device)
        self.mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
        self.device = device

    def __len__(self) -> int:
        return len(self.y)

    def batches(self, batch: int, train: bool):
        import torch.nn.functional as F
        n = len(self.y)
        idx = torch.randperm(n, device=self.device) if train else torch.arange(n, device=self.device)
        stop = n - batch + 1 if train else n
        for i in range(0, max(stop, 0), batch):
            b = idx[i:i + batch]
            x = self.x[b].float() / 255.0
            y = self.y[b].clone()
            if train:
                m = len(b)
                flip = torch.rand(m, device=self.device) < 0.5
                x[flip] = x[flip].flip(-1)
                y[flip] = 2 - y[flip]                       # 左 ↔ 右（FLIP = (2, 1, 0)）
                a = torch.empty(m, 1, 1, 1, device=self.device).uniform_(0.7, 1.3)
                c = torch.empty(m, 1, 1, 1, device=self.device).uniform_(-25 / 255, 25 / 255)
                x = (x * a + c).clamp(0, 1)
                blur = torch.rand(m, device=self.device) < 0.3
                if blur.any():
                    k = random.choice((3, 5, 7))
                    kern = torch.full((3, 1, 1, k), 1.0 / k, device=self.device)
                    x[blur] = F.conv2d(F.pad(x[blur], (k // 2, k // 2, 0, 0), mode="replicate"), kern, groups=3)
            yield (x - self.mean) / self.std, y


def evaluate(model, loader, device) -> dict:
    model.eval()
    conf = np.zeros((3, 3), int)
    if isinstance(loader, GpuFrames):
        loader = ((x, y.cpu()) for x, y in loader.batches(256, False))
    with torch.no_grad():
        for x, y in loader:
            pred = model(x.to(device)).argmax(1).cpu().numpy()
            for t, p in zip(y.numpy(), pred):
                conf[t, p] += 1
    recall = [conf[i, i] / max(conf[i].sum(), 1) for i in range(3)]
    return {"accuracy": float(np.trace(conf) / max(conf.sum(), 1)), "balanced_accuracy": float(np.mean(recall)),
            "recall_left_straight_right": [round(float(r), 3) for r in recall], "confusion_true_rows": conf.tolist()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "outputs" / "policy" / "data")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wd", type=float, default=1e-4, help="AdamW 權重衰減")
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--freeze", type=int, default=0, help="凍結 ResNet 前幾段（0–3）")
    ap.add_argument("--gpu-cache", action="store_true", help="資料放 GPU、增強在 GPU 上做、混合精度（074）")
    ap.add_argument("--test-data", type=Path, action="append", default=[],
                    help="另一份資料（policy_data 的輸出，全部畫面）：訓練完用最好的 checkpoint 評估，寫進 metrics.json 的 test（074）")
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    rows = list(csv.DictReader(open(a.data / "labels.csv")))
    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] == "val"]
    counts = np.bincount([int(r["cls"]) for r in tr], minlength=3)
    # 翻轉讓左右平均：權重用左右合併後的頻率
    eff = np.array([(counts[0] + counts[2]) / 2, counts[1], (counts[0] + counts[2]) / 2], float)
    weight = torch.tensor(eff.sum() / np.maximum(eff, 1) / 3, dtype=torch.float32)
    va_counts = np.bincount([int(r["cls"]) for r in va], minlength=3)
    print(f"訓練 {len(tr)} 張（左 {counts[0]} 直 {counts[1]} 右 {counts[2]}）、驗證 {len(va)} 張（{va_counts.tolist()}）", flush=True)
    device = torch.device("cuda")
    model = build_model(freeze=a.freeze).to(device)
    if a.gpu_cache:
        torch.backends.cudnn.benchmark = True
        dl_tr, dl_va = GpuFrames(a.data, tr, device), GpuFrames(a.data, va, device)
        steps = len(dl_tr) // a.batch
    else:
        dl_tr = torch.utils.data.DataLoader(FrameSet(a.data, tr, True), batch_size=a.batch, shuffle=True, num_workers=4, drop_last=True)
        dl_va = torch.utils.data.DataLoader(FrameSet(a.data, va, False), batch_size=a.batch, num_workers=4)
        steps = len(dl_tr)
    scaler = torch.amp.GradScaler("cuda", enabled=a.gpu_cache)
    opt = torch.optim.AdamW([p_ for p_ in model.parameters() if p_.requires_grad], lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * steps)
    loss_fn = nn.CrossEntropyLoss(weight=weight.to(device), label_smoothing=a.label_smoothing)
    a.out.mkdir(parents=True, exist_ok=True)
    size = list(cv2.imread(str(a.data / tr[0]["path"])).shape[1::-1])
    best, history = -1.0, []
    for ep in range(a.epochs):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        it = dl_tr.batches(a.batch, True) if a.gpu_cache else dl_tr
        for x, y in it:
            with torch.autocast("cuda", dtype=torch.float16, enabled=a.gpu_cache):
                loss = loss_fn(model(x.to(device)), y.to(device))
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(y); n += len(y)
        ev = evaluate(model, dl_va, device)
        history.append({"epoch": ep + 1, "train_loss": round(tot / max(n, 1), 4), **ev})
        print(f"第 {ep + 1} 輪 loss {tot / max(n, 1):.3f}  驗證 準確率 {ev['accuracy']:.3f} 平衡 {ev['balanced_accuracy']:.3f} "
              f"召回（左直右）{ev['recall_left_straight_right']}  {time.time() - t0:.0f} s", flush=True)
        if ev["balanced_accuracy"] > best:
            best = ev["balanced_accuracy"]
            torch.save({"model": model.state_dict(), "size": size, "classes": ["left", "straight", "right"]}, a.out / "best.pt")
    majority = float(va_counts.max() / max(va_counts.sum(), 1))
    test = {}
    if a.test_data:
        model.load_state_dict(torch.load(a.out / "best.pt", map_location="cpu")["model"])
        for td in a.test_data:
            trows = list(csv.DictReader(open(td / "labels.csv")))
            dl_te = (GpuFrames(td, trows, device) if a.gpu_cache else
                     torch.utils.data.DataLoader(FrameSet(td, trows, False), batch_size=a.batch, num_workers=4))
            test[str(td)] = evaluate(model, dl_te, device)
            print(f"測試 {td}：{len(trows)} 張，平衡準確率 {test[str(td)]['balanced_accuracy']:.3f} 召回 {test[str(td)]['recall_left_straight_right']}", flush=True)
    summary = {"train": len(tr), "val": len(va), "train_counts": counts.tolist(), "val_counts": va_counts.tolist(),
               "majority_baseline_accuracy": round(majority, 3), "best_balanced_accuracy": round(best, 3), "history": history,
               "args": {k: str(v) for k, v in vars(a).items()}, "test": test}
    (a.out / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"最好的平衡準確率 {best:.3f}（隨機 0.333）；全猜最多類的準確率 {majority:.3f}；存在 {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
