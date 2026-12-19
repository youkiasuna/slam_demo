"""Polycam 掃描（PLY）→ 實驗室俯視圖與障礙平面圖。

掃描只用於畫示意圖與評估地圖，不進入 SLAM / 導航。
步驟：
  1. 讀 PLY（binary_little_endian，頂點 x y z nx ny nz r g b [其他]、三角面）。
  2. 以朝上法向量的點擬合地板平面，把地板轉成水平、高度 0。
  3. 頂點＋三角面重心投影到 0.05 m 格：
     - 彩色俯視：每格取高度低於 ceiling_cut 的最高點顏色（去掉天花板）；
     - 障礙平面：高度在 [0.08, 1.8] m 的點（同 mapping/occupancy.py 的 obstacle_min_z / max_z）。
  4. 輸出圖與 summary.json（地板傾斜、範圍、面積）。

用法：pixi run python tools/lab_scan_plan.py outputs/lab_scan/lab_mesh_mesh.ply --out outputs/lab_scan/plan
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

TYPES = {"float": "<f4", "uchar": "u1", "int": "<i4", "double": "<f8", "uint": "<u4", "short": "<i2", "ushort": "<u2"}


def read_ply(path: Path):
    data = path.read_bytes()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    header = data[:end].decode("ascii").splitlines()
    assert "format binary_little_endian 1.0" in header, "只支援 binary_little_endian"
    elems, cur = [], None
    for line in header:
        t = line.split()
        if t[0] == "element":
            cur = {"name": t[1], "n": int(t[2]), "props": []}
            elems.append(cur)
        elif t[0] == "property":
            cur["props"].append(t[1:])
    off, out = end, {}
    for e in elems:
        if e["name"] == "vertex":
            dt = np.dtype([(p[1], TYPES[p[0]]) for p in e["props"]])
            out["v"] = np.frombuffer(data, dt, e["n"], off)
            off += e["n"] * dt.itemsize
        elif e["name"] == "face":
            p = e["props"][0]
            assert p[0] == "list", p
            dt = np.dtype([("cnt", TYPES[p[1]]), ("idx", TYPES[p[2]], 3)])
            f = np.frombuffer(data, dt, e["n"], off)
            assert np.all(f["cnt"] == 3), "只支援三角面"
            out["f"] = f["idx"]
            off += e["n"] * dt.itemsize
    return out


def level_floor(p: np.ndarray, n: np.ndarray):
    """擬合地板平面 z = ax + by + c，回傳把地板轉成水平的旋轉與高度偏移。"""
    lo = np.percentile(p[:, 2], 20)
    q = p[(n[:, 2] > 0.95) & (p[:, 2] < lo + 0.3)]
    for _ in range(4):
        A = np.c_[q[:, 0], q[:, 1], np.ones(len(q))]
        c, *_ = np.linalg.lstsq(A, q[:, 2], rcond=None)
        r = q[:, 2] - A @ c
        q = q[np.abs(r) < max(0.02, 2 * r.std())]
    normal = np.array([-c[0], -c[1], 1.0])
    normal /= np.linalg.norm(normal)
    z = np.array([0, 0, 1.0])
    axis = np.cross(normal, z)
    s, cth = np.linalg.norm(axis), normal @ z
    if s < 1e-9:
        R = np.eye(3)
    else:
        k = axis / s
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        R = np.eye(3) + s * K + (1 - cth) * K @ K
    pr = q @ R.T
    return R, float(np.median(pr[:, 2])), float(np.degrees(np.arccos(cth))), len(q), float(r.std())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ply", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--res", type=float, default=0.05)
    ap.add_argument("--obs-min", type=float, default=0.08)
    ap.add_argument("--obs-max", type=float, default=1.8)
    ap.add_argument("--low-max", type=float, default=0.3, help="低障礙上限，同 mapping/occupancy.py 標 free 的射線高度 0.3 m")
    ap.add_argument("--ceiling-cut", type=float, default=2.2)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    m = read_ply(a.ply)
    v, f = m["v"], m["f"]
    p = np.c_[v["x"], v["y"], v["z"]].astype(float)
    n = np.c_[v["nx"], v["ny"], v["nz"]].astype(float)
    col = np.c_[v["red"], v["green"], v["blue"]].astype(np.uint8)
    R, z0, tilt, nfloor, fstd = level_floor(p, n)
    p = p @ R.T
    p[:, 2] -= z0
    n = n @ R.T
    # 牆的方向：近乎水平的法向量，角度乘 4 取圓平均（把 90° 的倍數疊在一起）
    w = (np.abs(n[:, 2]) < 0.2) & (p[:, 2] > 0.3) & (p[:, 2] < 2.5)
    ang = np.arctan2(n[w, 1], n[w, 0])
    yaw = np.arctan2(np.sin(4 * ang).mean(), np.cos(4 * ang).mean()) / 4
    cz, sz = np.cos(-yaw), np.sin(-yaw)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1.0]])
    p = p @ Rz.T
    n = n @ Rz.T
    R = Rz @ R
    dn = n[:, 2] < -0.9      # 朝下的面＝天花板，取高度直方圖峰值
    hh, ee = np.histogram(p[dn, 2], bins=np.arange(1.5, 5.0, 0.02))
    ceil_h = float(ee[np.argmax(hh)] + 0.01)
    # 三角面重心補足大面（牆、地板）的取樣密度
    cen = p[f].mean(1)
    ccol = col[f].mean(1).astype(np.uint8)
    P = np.r_[p, cen]
    C = np.r_[col, ccol]

    x0, y0 = P[:, 0].min(), P[:, 1].min()
    W = int(np.ceil((P[:, 0].max() - x0) / a.res)) + 1
    H = int(np.ceil((P[:, 1].max() - y0) / a.res)) + 1
    ix = ((P[:, 0] - x0) / a.res).astype(int)
    iy = ((P[:, 1] - y0) / a.res).astype(int)

    # 彩色俯視：每格最高（低於 ceiling_cut）點的顏色
    keep = P[:, 2] < a.ceiling_cut
    order = np.argsort(P[keep, 2])
    top = np.full((H, W, 3), 255, np.uint8)
    seen = np.zeros((H, W), bool)
    kx, ky, kc = ix[keep][order], iy[keep][order], C[keep][order]
    top[ky, kx] = kc          # 依高度排序後寫入，最後寫的是最高點
    seen[ky, kx] = True

    obs_pts = (P[:, 2] >= a.obs_min) & (P[:, 2] <= a.obs_max)
    obs = np.zeros((H, W), bool)
    obs[iy[obs_pts], ix[obs_pts]] = True
    # 低障礙：只看車身高度以下（車子在桌下能看到地板，桌面不擋）
    low_pts = (P[:, 2] >= a.obs_min) & (P[:, 2] <= a.low_max)
    obs_low = np.zeros((H, W), bool)
    obs_low[iy[low_pts], ix[low_pts]] = True
    floor_pts = P[:, 2] < a.obs_min
    floor = np.zeros((H, W), bool)
    floor[iy[floor_pts], ix[floor_pts]] = True
    free = floor & ~obs

    # 房間內牆尺寸：取高於家具的牆面點（wall_band），沿 x、y 找兩端牆面（各取 1% / 99% 分位）
    wb = (P[:, 2] > 1.9) & (P[:, 2] < 2.3)
    wx = np.percentile(P[wb, 0], [1, 99])
    wy = np.percentile(P[wb, 1], [1, 99])
    # 只取接近天花板的牆面點（2.5–3.1 m，高於櫃子），沿另一軸分段量兩端牆的位置（2% / 98% 分位）
    hb = (P[:, 2] > 2.5) & (P[:, 2] < 3.1)
    nP = np.r_[n, n[f].mean(1)]
    slices = {"width_x_by_y": {}, "length_y_by_x": {}}
    for y_ in np.arange(np.floor(P[hb, 1].min()) + 1, P[hb, 1].max(), 2.0):
        sel = hb & (np.abs(P[:, 1] - y_) < 0.3) & (np.abs(nP[:, 0]) > 0.8)
        if sel.sum() > 50:
            lo_, hi_ = np.percentile(P[sel, 0], [2, 98])
            slices["width_x_by_y"][f"{y_:.1f}"] = [round(float(lo_), 2), round(float(hi_), 2), round(float(hi_ - lo_), 2)]
    for x_ in np.arange(np.floor(P[hb, 0].min()) + 1, P[hb, 0].max(), 1.0):
        sel = hb & (np.abs(P[:, 0] - x_) < 0.3) & (np.abs(nP[:, 1]) > 0.8)
        if sel.sum() > 50:
            lo_, hi_ = np.percentile(P[sel, 1], [2, 98])
            slices["length_y_by_x"][f"{x_:.1f}"] = [round(float(lo_), 2), round(float(hi_), 2), round(float(hi_ - lo_), 2)]

    np.savez_compressed(a.out / "plan_grid.npz", obs=obs, obs_low=obs_low, free=free, seen=seen, top=top,
                        origin=np.array([x0, y0]), res=a.res, R=R, z0=z0)
    cell = a.res ** 2
    summary = {
        "source": str(a.ply),
        "vertices": int(len(v)), "faces": int(len(f)),
        "floor_tilt_deg": round(tilt, 3), "yaw_to_walls_deg": round(float(np.degrees(yaw)), 2),
        "room_wall_x_m": [round(float(x), 3) for x in wx], "room_wall_y_m": [round(float(y), 3) for y in wy],
        "room_length_x_m": round(float(wx[1] - wx[0]), 3), "room_length_y_m": round(float(wy[1] - wy[0]), 3), "floor_fit_points": nfloor, "floor_fit_resid_std_m": round(fstd, 4),
        "ceiling_m": round(ceil_h, 2),
        "height_above_floor_max_m": round(float(np.percentile(p[:, 2], 99.9)), 3),
        "extent_x_m": round(float(np.ptp(P[:, 0])), 3), "extent_y_m": round(float(np.ptp(P[:, 1])), 3),
        "wall_slices_m": slices,
        "grid_res_m": a.res, "obstacle_band_m": [a.obs_min, a.obs_max],
        "obstacle_area_m2": round(float(obs.sum() * cell), 2),
        "low_obstacle_band_m": [a.obs_min, a.low_max], "low_obstacle_area_m2": round(float(obs_low.sum() * cell), 2),
        "free_floor_area_m2": round(float(free.sum() * cell), 2),
        "seen_area_m2": round(float(seen.sum() * cell), 2),
    }
    (a.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ext = [x0, x0 + W * a.res, y0, y0 + H * a.res]
    for name, img in [("top_color", top), ("plan", None)]:
        fig, ax = plt.subplots(figsize=(8, 8 * H / W))
        if img is None:
            g = np.full((H, W, 3), 200, np.uint8)
            g[free] = 255
            g[obs] = 0
            img = g
        ax.imshow(img, origin="lower", extent=ext, interpolation="nearest")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(a.out / f"{name}.png", dpi=150)
        plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
