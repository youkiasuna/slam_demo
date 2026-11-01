"""離線 VIO 估計第一次偏離真值超過門檻的時間（更新紀錄 064 重算 056 用）。

開始移動後的前 15 s 用 yaw + 平移（4 自由度）對齊估計與真值，之後每個估計位姿和最近的真值比，
回報誤差第一次超過各門檻的秒數（從開始移動算；0 表示對齊的 15 s 內就已經超過，「—」表示全程沒超過）。
開頭 15 s 常幾乎是直線，3 維旋轉繞那條線不可觀，所以只對齊 yaw。

  pixi run python tools/diverge_time.py --run outputs/runs/<run> --label stereo [--window 15] [--thresholds 0.5 1.0]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def align_yaw(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ms, md = src.mean(0), dst.mean(0)
    a, b = src[:, :2] - ms[:2], dst[:, :2] - md[:2]
    yaw = np.arctan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a * b).sum())
    c, s = np.cos(yaw), np.sin(yaw)
    r = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return r, md - r @ ms


def first_exceed(run: Path, label: str, window: float, thresholds: list[float]) -> list[float | None]:
    ev = json.loads((run / "slam" / label / f"eval_{label}.json").read_text())
    truth = np.loadtxt(run / "truth.tum")
    est = np.loadtxt(run / "slam" / label / "estimate.tum")
    tt, pt, te, pe = truth[:, 0], truth[:, 1:4], est[:, 0], est[:, 1:4]
    t0 = tt[0] + ev["motion_start_s"]
    gt = pt[np.clip(np.searchsorted(tt, te), 0, len(tt) - 1)]
    win = (te >= t0) & (te <= t0 + window)
    r, t = align_yaw(pe[win], gt[win])
    err = np.linalg.norm(pe @ r.T + t - gt, axis=1)
    out = []
    for th in thresholds:
        hit = np.flatnonzero((te >= t0) & (err > th))
        out.append(float(te[hit[0]] - t0) if len(hit) else None)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, nargs="+", required=True)
    parser.add_argument("--label", nargs="+", required=True)
    parser.add_argument("--window", type=float, default=15.0)
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.5, 1.0])
    args = parser.parse_args()
    for run in args.run:
        for label in args.label:
            res = first_exceed(run, label, args.window, args.thresholds)
            cells = ", ".join(f"> {th} m：{'—' if v is None else f'{v:.0f} s'}" for th, v in zip(args.thresholds, res))
            print(f"{run.name} {label}：{cells}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
