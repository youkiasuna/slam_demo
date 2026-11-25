"""行為模仿（behavior cloning）資料：實車錄影的 /camera/image_raw 配上人遙控的 /cmd_vel（更新紀錄 072）。

每張影像的標籤 = 影像時間 + label_delay_s 時的遙控指令（人看到畫面到按下去有反應時間）；
沒有指令（遙控網頁閒置時不發布，070 之前的版本閒置時發 0）、或 v < min_v 且 |w| < turn_w → 停著，不收；倒車也不收（鏡頭看不到後面，學不到）。
轉向分三類：左（w ≥ turn_w）、直（|w| < turn_w）、右（w ≤ −turn_w）；線速度另外存，之後可以做回歸。
驗證集用時間區塊切（每段錄影切成 block_s 秒的塊，每 val_every 塊取 1 塊），相鄰影格不會同時出現在訓練與驗證。
自動駕駛開著的時段（錄影裡有 /auto_drive/enable 且最近 0.5 s 是 true）不收：那時的 /cmd_vel 是模型自己送的，不是人的示範（074）。

輸出：<out>/frames/<run>/<ns>.jpg（縮成 --size）與 <out>/labels.csv（run, t, v, w, cls, split, path）

  pixi run python drive/policy_data.py --runs outputs/real/train1120_1_* [...] --out outputs/policy/data
"""

from __future__ import annotations

import argparse
import bisect
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

CLASSES = ("left", "straight", "right")


def steer_class(w: float, turn_w: float) -> int:
    return 0 if w >= turn_w else 2 if w <= -turn_w else 1


def label_at(t: float, cmd_t: list[float], cmd: list[tuple[float, float]], delay: float, max_age: float = 0.3):
    """t + delay 時最新的指令；太舊（遙控沒在發布）回傳 None。"""
    i = bisect.bisect_right(cmd_t, t + delay) - 1
    if i < 0 or t + delay - cmd_t[i] > max_age:
        return None
    return cmd[i]


def split_of(t: float, t0: float, block_s: float, val_every: int) -> str:
    return "val" if int((t - t0) // block_s) % val_every == val_every - 1 else "train"


def motion_detector(bag: Path, vib_thresh: float, win_s: float = 0.5):
    """IMU 加速度的高頻震動（扣 0.25 s 移動平均後的標準差，三軸取最大）超過 vib_thresh 就算車子在動。
    2026-11-20 實車：靜止 0.02 m/s²（vib_by_motion 開頭靜止段）、開車 0.3–1.3 m/s²。回傳 moving(t)。"""
    from bag_utils import read_timed
    t, a = [], []
    for _, _, m in read_timed(bag, ["/imu/data"]):
        t.append(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)
        a.append((m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z))
    if not t:
        return lambda _t: True
    t, a = np.array(t), np.array(a)
    k = 50
    hp = a - np.stack([np.convolve(a[:, i], np.ones(k) / k, "same") for i in range(3)], 1)
    edges = np.arange(t[0], t[-1] + win_s, win_s)
    idx = np.clip(np.searchsorted(edges, t) - 1, 0, len(edges) - 1)
    vib = np.zeros(len(edges))
    for j in range(len(edges)):
        sel = hp[idx == j]
        vib[j] = sel.std(0).max() if len(sel) > 10 else 0.0

    def moving(tt: float) -> bool:
        j = int((tt - edges[0]) // win_s)
        return 0 <= j < len(vib) and vib[max(j - 1, 0):j + 2].max() > vib_thresh
    return moving


def extract(run: Path, out: Path, size: tuple[int, int], delay: float, turn_w: float, block_s: float, val_every: int,
            writer, min_v: float = 0.03, vib_thresh: float = 0.1) -> dict:
    from bag_utils import read_timed
    bag = run / "bag"
    cmd_t, cmd = [], []
    for _, t_ns, m in read_timed(bag, ["/cmd_vel"]):
        cmd_t.append(t_ns * 1e-9)
        cmd.append((m.linear.x, m.angular.z))
    stats = {"run": run.name, "frames": 0, "kept": 0, "idle": 0, "reverse": 0, "not_moving": 0, "auto": 0, "by_class": [0, 0, 0]}
    if not cmd_t:
        return stats
    en_t, en_v = [], []
    for _, t_ns, m in read_timed(bag, ["/auto_drive/enable"]):
        en_t.append(t_ns * 1e-9)
        en_v.append(bool(m.data))

    def auto_on(t: float) -> bool:
        i = bisect.bisect_right(en_t, t) - 1
        return i >= 0 and t - en_t[i] < 0.5 and en_v[i]
    moving = motion_detector(bag, vib_thresh)
    fdir = out / "frames" / run.name
    fdir.mkdir(parents=True, exist_ok=True)
    t0 = None
    for _, _, m in read_timed(bag, ["/camera/image_raw"]):
        stats["frames"] += 1
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        t0 = t if t0 is None else t0
        lab = label_at(t, cmd_t, cmd, delay)
        if en_t and (auto_on(t) or auto_on(t + delay)):
            stats["auto"] += 1
            continue
        if lab is None or (abs(lab[0]) < min_v and abs(lab[1]) < turn_w):   # 搖桿的小雜訊（v 0.005、w 0.03）也算停著
            stats["idle"] += 1
            continue
        if lab[0] <= -min_v:
            stats["reverse"] += 1
            continue
        if not moving(t):   # 有指令但車子沒動（馬達沒電、輪子卡住）：畫面和標籤對不上
            stats["not_moving"] += 1
            continue
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)
        if m.encoding.lower().startswith("rgb"):
            img = img[..., ::-1]
        small = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        path = fdir / f"{m.header.stamp.sec}{m.header.stamp.nanosec:09d}.jpg"
        cv2.imwrite(str(path), small, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cls = steer_class(lab[1], turn_w)
        writer.writerow([run.name, f"{t:.3f}", f"{lab[0]:.3f}", f"{lab[1]:.3f}", cls,
                         split_of(t, t0, block_s, val_every), str(path.relative_to(out))])
        stats["kept"] += 1
        stats["by_class"][cls] += 1
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "policy" / "data")
    ap.add_argument("--size", default="224x168", help="存檔的影像大小（寬x高）")
    ap.add_argument("--label-delay-s", type=float, default=0.2)
    ap.add_argument("--turn-w", type=float, default=0.15, help="|角速度指令| ≥ 這個值算轉彎（rad/s）")
    ap.add_argument("--block-s", type=float, default=20.0)
    ap.add_argument("--val-every", type=int, default=5)
    a = ap.parse_args()
    size = tuple(int(v) for v in a.size.lower().split("x"))
    a.out.mkdir(parents=True, exist_ok=True)
    total = [0, 0, 0]
    with open(a.out / "labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "t", "v", "w", "cls", "split", "path"])
        for run in a.runs:
            s = extract(run, a.out, size, a.label_delay_s, a.turn_w, a.block_s, a.val_every, w)
            total = [x + y for x, y in zip(total, s["by_class"])]
            print(f"{s['run']}：影像 {s['frames']}、收 {s['kept']}（左 {s['by_class'][0]} 直 {s['by_class'][1]} 右 {s['by_class'][2]}）、"
                  f"停著 {s['idle']}、倒車 {s['reverse']}、有指令但車沒動 {s['not_moving']}、自動駕駛 {s['auto']}", flush=True)
    print(f"合計 左 {total[0]} 直 {total[1]} 右 {total[2]}，寫入 {a.out / 'labels.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
