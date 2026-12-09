"""依場景的障礙物配置自動選房間內部的導航目標（建圖圈只繞外圈，內部是沒看過的區域）。

做法：房間內部（迴環走廊內側）每 0.1 m 一點，算到最近障礙物邊緣的距離（間隙）；先選中央附近間隙最大的點，
之後每次選「間隙夠、離已選目標最遠」的點，最後回到出發點。手選的 seed 42 目標（nav/config/goals_interior.json）
間隙 0.59–1.3 m；這裡預設要求至少 0.6 m（車身半對角線 0.27 m + 定位誤差）。

  python tools/interior_goals.py --manifest outputs/runs/<錄影>/world.json --out <goals.json>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

LOOP_CORRIDOR_HALF_M = 0.7   # 與 sim/generate_world.py 相同：走廊內不放障礙物
INTERIOR_MARGIN_M = 0.3      # 離走廊再往內，建圖圈沿著走廊時看不清楚的區域


def clearance_map(manifest: dict, step: float = 0.1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """房間內部格點 (xs, ys) 與每點到最近障礙物或牆的距離。"""
    half = manifest["room_half_m"] - 0.1
    xs = np.arange(-half + step / 2, half, step)
    xx, yy = np.meshgrid(xs, xs)
    d = half - np.maximum(np.abs(xx), np.abs(yy))   # 到牆
    for o in manifest["obstacles"]:
        dx = np.abs(xx - o["x"]) - o["sx"] / 2
        dy = np.abs(yy - o["y"]) - o["sy"] / 2
        outside = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0))
        inside = np.minimum(np.maximum(dx, dy), 0)
        d = np.minimum(d, outside + inside)
    return xx, yy, d


def pick_goals_real(manifest: dict, n: int, min_clearance: float, min_spacing: float) -> list[list[float]]:
    """實際場地（110）：沿實車建圖圈路線每 0.1 m 取候選點（車子真的開過、確定能到），
    離障礙物 ≥ min_clearance 的裡面，先挑離出發點最遠的，之後每次挑離已選的最遠的（間距 ≥ min_spacing）。"""
    route = np.array(manifest["loop_route_world"], float)
    cand = []
    for a, b in zip(route[:-1], route[1:]):
        k = max(1, int(np.hypot(*(b - a)) / 0.1))
        cand += [a + (b - a) * t / k for t in range(k)]
    cand = np.array(cand)
    xx, yy, d = clearance_map(manifest)
    step = xx[0, 1] - xx[0, 0]
    ix = np.clip(np.round((cand[:, 0] - xx[0, 0]) / step).astype(int), 0, xx.shape[1] - 1)
    iy = np.clip(np.round((cand[:, 1] - yy[0, 0]) / step).astype(int), 0, yy.shape[0] - 1)
    pts = cand[d[iy, ix] >= min_clearance]
    start = np.array(manifest["start_xy_yaw"][:2])
    chosen = [start]
    goals = []
    while len(goals) < n and len(pts):
        dist = np.min([np.hypot(*(pts - c).T) for c in chosen], axis=0)
        if dist.max() < min_spacing:
            break
        p = pts[np.argmax(dist)]
        chosen.append(p)
        goals.append([round(float(p[0]), 2), round(float(p[1]), 2)])
    return goals + [[float(start[0]), float(start[1])]]


def pick_goals(manifest: dict, n: int = 3, min_clearance: float = 0.6, min_spacing: float = 1.5) -> list[list[float]]:
    if manifest.get("real"):
        return pick_goals_real(manifest, n, min_clearance, min_spacing)
    xx, yy, d = clearance_map(manifest)
    r = manifest["loop_route_world"][0][0] if manifest.get("loop_route_world") else -manifest["room_half_m"] + 1.2
    inner = abs(r) - LOOP_CORRIDOR_HALF_M - INTERIOR_MARGIN_M
    interior = (np.abs(xx) < inner) & (np.abs(yy) < inner) & (d >= min_clearance)
    pts = np.stack([xx[interior], yy[interior]], axis=1)
    clr = d[interior]
    if len(pts) == 0:
        return []
    # 第一個：中央附近（1.5 m 內）間隙最大
    near_center = np.hypot(pts[:, 0], pts[:, 1]) < 1.5
    first = np.argmax(np.where(near_center, clr, -1)) if near_center.any() else np.argmax(clr)
    chosen = [pts[first]]
    while len(chosen) < n:
        dist = np.min([np.hypot(*(pts - c).T) for c in chosen], axis=0)
        ok = dist >= min_spacing
        if not ok.any():
            break
        chosen.append(pts[np.argmax(np.where(ok, dist, -1))])
    start = manifest["start_xy_yaw"][:2]
    return [[round(float(x), 2), round(float(y), 2)] for x, y in chosen] + [[float(start[0]), float(start[1])]]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=3, help="內部目標數（之後再加回到出發點）")
    ap.add_argument("--min-clearance", type=float, default=0.6)
    args = ap.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    goals = pick_goals(manifest, args.n, args.min_clearance)
    xx, yy, d = clearance_map(manifest)
    clr = [float(d.flat[np.argmin(np.hypot(xx - g[0], yy - g[1]))]) for g in goals]
    out = {"說明": f"seed {manifest['seed']}：tools/interior_goals.py 自動選的房間內部目標（間隙 "
                   f"{', '.join(f'{c:.2f}' for c in clr)} m），最後回到出發點。需要 ALLOW_UNKNOWN=1",
           "seed": manifest["seed"],   # run_nav_sim.sh 檢查和這次的 SEED 一樣（更新紀錄 085）
           "goals": goals}
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))
    return 0 if len(goals) == args.n + 1 else 1


if __name__ == "__main__":
    raise SystemExit(main())
