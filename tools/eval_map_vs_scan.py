"""SLAM 佔據格地圖 vs Polycam 掃描平面圖（tools/lab_scan_plan.py 的 plan_grid.npz）。

掃描只當評估用的參考，不進入 SLAM / 導航。
1. 對齊：在旋轉（1° 一格，再 0.2° 細找）、尺度（0.90–1.10）與平移上搜尋，
   分數 = SLAM 障礙格落在掃描障礙（膨脹 1 格）內的數量 + SLAM 空地格落在掃描空地內的數量
   − 兩者落在對方類別的數量。平移用 FFT 互相關一次算完。
2. 指標（容許 tol 格）：
   - 障礙 precision：SLAM 障礙格中，距掃描障礙 ≤ tol 的比例；
   - 障礙 recall：掃描障礙的「邊界格」（鄰接掃描空地）中，在 SLAM 已知範圍內、距 SLAM 障礙 ≤ tol 的比例；
   - 空地 precision：SLAM 空地格中，掃描也是空地的比例（1 − 誤標可通行）；
   - 空地 recall：掃描空地格中（限 SLAM 已知範圍內）SLAM 也標空地的比例。
用法：pixi run python tools/eval_map_vs_scan.py outputs/maps/<map>/map.npz outputs/lab_scan/plan/plan_grid.npz --out outputs/lab_scan/eval
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi


def slam_cells(path: Path):
    z = np.load(path)
    L, res, (ox, oy) = z["logodds"], float(z["resolution"]), z["origin_xy"]
    occ, free = L >= 0.6, L <= -0.6
    def pts(mask):
        r, c = np.nonzero(mask)
        return np.c_[ox + (c + 0.5) * res, oy + (r + 0.5) * res]
    return pts(occ), pts(free), res


def raster(xy, shape, origin, res):
    ix = np.floor((xy[:, 0] - origin[0]) / res).astype(int)
    iy = np.floor((xy[:, 1] - origin[1]) / res).astype(int)
    ok = (ix >= 0) & (iy >= 0) & (ix < shape[1]) & (iy < shape[0])
    g = np.zeros(shape, bool)
    g[iy[ok], ix[ok]] = True
    return g


def transform(xy, th, s, t=(0.0, 0.0)):
    c, si = np.cos(th), np.sin(th)
    return s * (xy @ np.array([[c, -si], [si, c]]).T) + np.asarray(t)


def best_shift(src_occ, src_free, A_occ, A_free, B_bad_occ, B_bad_free):
    """回傳平移（格）與分數：src 平移 (dy, dx) 後，與目標的匹配分數，用 FFT 互相關。"""
    F = np.fft.rfft2
    I = np.fft.irfft2
    sh = A_occ.shape
    so, sf = F(src_occ.astype(float), sh), F(src_free.astype(float), sh)
    score = I(np.conj(so) * F(A_occ.astype(float)) + np.conj(sf) * F(A_free.astype(float))
              - np.conj(so) * F(B_bad_occ.astype(float)) - np.conj(sf) * F(B_bad_free.astype(float)), sh)
    k = np.unravel_index(np.argmax(score), sh)
    return k, float(score[k])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("slam_map", type=Path)
    ap.add_argument("scan_plan", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fix-scale", type=float, default=None, help="固定尺度（例如 1.0 = 相信 SLAM 的公尺尺度）")
    ap.add_argument("--tol", type=int, default=1, help="容許誤差（格）")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    occ_xy, free_xy, sres = slam_cells(a.slam_map)
    g = np.load(a.scan_plan)
    s_obs, s_free, res, org = g["obs"], g["free"], float(g["res"]), g["origin"]
    s_low = g["obs_low"]
    assert abs(sres - res) < 1e-9
    # 目標格加大邊界，讓平移搜尋有空間
    pad = 80
    obs = np.pad(s_obs, pad)
    sfree = np.pad(s_free, pad)
    low = np.pad(s_low, pad)
    org = org - pad * res
    shape = obs.shape
    obs_d = ndi.binary_dilation(obs, iterations=1)
    free_e = sfree & ~obs_d

    cen = occ_xy.mean(0)
    best = None
    scores = []
    def search(ths, ss):
        nonlocal best
        for s in ss:
            for th in ths:
                o = transform(occ_xy - cen, th, s)
                f = transform(free_xy - cen, th, s)
                # 放在網格中央當作平移起點
                mid = org + np.array(shape[::-1]) * res / 2
                ro, rf = raster(o + mid, shape, org, res), raster(f + mid, shape, org, res)
                (dy, dx), sc = best_shift(ro, rf, obs_d, free_e, free_e, obs)
                dy = dy - shape[0] if dy > shape[0] // 2 else dy
                dx = dx - shape[1] if dx > shape[1] // 2 else dx
                scores.append((float(s), float(np.degrees(th)), sc))
                if best is None or sc > best["score"]:
                    best = dict(score=sc, th=th, s=s, t=mid + np.array([dx, dy]) * res)
    search(np.radians(np.arange(0, 360, 1.0)), [1.0])
    th0 = best["th"]
    if a.fix_scale is None:
        search(th0 + np.radians(np.arange(-2, 2.01, 0.2)), np.arange(0.80, 1.201, 0.01))
        th0, s0 = best["th"], best["s"]
        search(th0 + np.radians(np.arange(-0.5, 0.51, 0.1)), s0 + np.arange(-0.01, 0.0101, 0.0025))
    else:
        best = None
        search(th0 + np.radians(np.arange(-3, 3.01, 0.2)), [a.fix_scale])
        th0 = best["th"]
        search(th0 + np.radians(np.arange(-0.3, 0.31, 0.05)), [a.fix_scale])

    o = transform(occ_xy - cen, best["th"], best["s"], best["t"])
    f = transform(free_xy - cen, best["th"], best["s"], best["t"])
    ro, rf = raster(o, shape, org, res), raster(f, shape, org, res)
    known = ndi.binary_closing(ro | rf, iterations=2)
    tol = a.tol
    obs_tol = ndi.binary_dilation(obs, iterations=tol) if tol else obs
    ro_tol = ndi.binary_dilation(ro, iterations=tol) if tol else ro
    edge = obs & ndi.binary_dilation(sfree, iterations=1)
    m = dict(
        slam_map=str(a.slam_map), scan_plan=str(a.scan_plan), tol_cells=tol, res_m=res,
        rot_deg=round(float(np.degrees(best["th"])) % 360, 2), scale=round(float(best["s"]), 4),
        occ_cells=int(ro.sum()), free_cells=int(rf.sum()),
        occ_precision=round(float((ro & obs_tol).sum() / ro.sum()), 3),
        occ_recall=round(float((edge & known & ro_tol).sum() / max(1, (edge & known).sum())), 3),
        free_precision=round(float((rf & ~obs).sum() / rf.sum()), 3),
        free_marked_on_scan_obstacle=round(float((rf & obs).sum() / rf.sum()), 3),
        free_precision_low=round(float((rf & ~low).sum() / rf.sum()), 3),
        free_on_low_obstacle=round(float((rf & low).sum() / rf.sum()), 3),
        free_recall=round(float((sfree & known & rf).sum() / max(1, (sfree & known).sum())), 3),
        slam_cells_outside_scan=round(float(((ro | rf) & ~(obs | sfree)).sum() / (ro | rf).sum()), 3),
    )
    by_s = {}
    for s_, _, sc in scores:
        by_s[round(s_, 4)] = max(by_s.get(round(s_, 4), -1e18), sc)
    m["score_by_scale"] = {k: round(v) for k, v in sorted(by_s.items()) if abs(k * 100 - round(k * 100)) < 1e-6}
    (a.out / "metrics.json").write_text(json.dumps(m, ensure_ascii=False, indent=2))
    np.savez_compressed(a.out / "aligned.npz", ro=ro, rf=rf, obs=obs, free=sfree, origin=org, res=res,
                        th=best["th"], s=best["s"], t=best["t"], cen=cen)
    print(json.dumps(m, ensure_ascii=False, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    img = np.full(shape + (3,), 1.0)
    img[sfree] = (0.93, 0.93, 0.93)
    img[obs] = (0.55, 0.55, 0.55)
    img[rf & ~obs] = (0.75, 0.88, 1.0)
    img[rf & obs] = (1.0, 0.75, 0.3)
    img[ro & obs_tol] = (0.0, 0.25, 0.7)
    img[ro & ~obs_tol] = (0.85, 0.1, 0.1)
    ys, xs = np.nonzero(obs | sfree | ro | rf)
    sl = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
    ext = [org[0] + xs.min() * res, org[0] + (xs.max() + 1) * res, org[1] + ys.min() * res, org[1] + (ys.max() + 1) * res]
    fig, ax = plt.subplots(figsize=(7, 9))
    ax.imshow(img[sl], origin="lower", extent=ext, interpolation="nearest")
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    fig.tight_layout()
    fig.savefig(a.out / "overlay.png", dpi=150)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
