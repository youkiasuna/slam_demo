"""建圖圈關鍵幀的位姿圖優化（更新紀錄 050）。

迴環修正原本只用一個約束（建圖圈結束時對起點關鍵幀的量測），照走過的距離線性分攤漂移。漂移不是均勻累積時（轉彎、某一段 VIO 尺度偏），
中間的關鍵幀還是偏，房間內部的障礙物（建圖圈從遠處看到）就畫歪。這裡把所有能互相比對的關鍵幀都當約束一起優化：

  節點：建圖圈關鍵幀相機的平面位姿 (x, y, yaw)，起點關鍵幀固定（出發前存的，VIO 還沒漂）；最後一幀（迴環量測那張）也是節點。
  里程邊：相鄰節點之間 VIO 的相對位姿（權重隨距離下降，VIO 誤差隨距離累積）。
  迴環邊：沿路相隔夠遠、位置接近、朝向相近的關鍵幀對，i 的 ORB 特徵對 j 的 3D 點做 PnP，得到 i 相對 j 的位姿
  （j 自己的漂移不影響）；迴環量測（最後一幀對起點）也是一條。
  求解：Cauchy 損失（錯的比對影響有限）；081 起是自己寫的稀疏 LM（見 optimize）。

離線在 b48 / b48b 的 6 次建圖圈上（關鍵幀相機位置和真值比，中位 / 90%）：線性分攤 0.03–0.23 / 0.10–0.35 m，
位姿圖 0.03–0.20 / 0.05–0.37 m；3 次明顯變好（例如 0.18 / 0.23 → 0.03 / 0.05 m），沒有一次明顯變差。

外觀迴環（更新紀錄 081）：上面的迴環邊只在 VIO 認為兩幀「位置接近、朝向相近」時才比對，漂移大時（實車 12-02 第 2 輪整圈漂 1.8 m、27°）
真的迴環被擋掉；而且整個位姿圖只在最後回到起點、迴環量測成功時才跑（第 3 輪停車方向和出發相反，途中第二圈一路經過第一圈的地方也沒用到）。
detect_loops：每個新關鍵幀對走過距離差 ≥ min_gap_m 的所有舊關鍵幀比 ORB（比例測試通過的數量 = 外觀分數），前 top_k 名做 PnP。
不看 VIO 位置，所以錯的比對比較多（模擬 148 圈：全部配對、內點 ≥ 30 時錯 30%），要 PnP 內點夠多（relocalizer 預設 100），再用 loop_support 篩：同一段迴環在相鄰關鍵幀也要有另一條邊，
兩條邊經兩邊的 VIO 串成一圈閉合誤差小（ORB-SLAM 的連續性檢查的概念）。lap_graph 的迴環量測改成可以沒有（沒回到起點時只用途中的迴環）。
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import spsolve


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def pose2(t: np.ndarray) -> np.ndarray:
    """4×4 → 平面位姿 (x, y, yaw)。"""
    return np.array([t[0, 3], t[1, 3], math.atan2(t[1, 0], t[0, 0])])


def rel2(a, b) -> np.ndarray:
    """b 在 a 座標系裡的平面位姿。"""
    c, s = math.cos(a[2]), math.sin(a[2])
    dx, dy = b[0] - a[0], b[1] - a[1]
    return np.array([c * dx + s * dy, -s * dx + c * dy, wrap(b[2] - a[2])])


def correction2(before, after) -> np.ndarray:
    """左乘到 map 座標、把 before 移到 after 的平面剛體變換 (tx, ty, yaw)：after = R(yaw)·before + t。"""
    yaw = wrap(after[2] - before[2])
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([after[0] - (c * before[0] - s * before[1]), after[1] - (s * before[0] + c * before[1]), yaw])


def pnp_relative(kp_i, desc_i, desc_j, pts_j, t_map_cam_j, intr, matcher, min_inliers: int = 30):
    """i 的特徵（像素 kp_i、描述子 desc_i）對 j 的 3D 點（map 座標）做 PnP，回傳 (i 相對 j 的平面位姿, 內點數) 或 None。"""
    ok = np.isfinite(pts_j).all(axis=1)
    if ok.sum() < min_inliers or desc_i is None or len(desc_i) < min_inliers:
        return None
    dj, pj = desc_j[ok], pts_j[ok]
    good = [a for a, b in (m for m in matcher.knnMatch(desc_i, dj, k=2) if len(m) == 2) if a.distance < 0.75 * b.distance]
    if len(good) < min_inliers:
        return None
    obj = np.array([pj[g.trainIdx] for g in good], np.float64)
    img = np.array([kp_i[g.queryIdx] for g in good], np.float64)
    found, rvec, tvec, inl = cv2.solvePnPRansac(obj, img, intr, None, reprojectionError=3.0, iterationsCount=200,
                                                confidence=0.99, flags=cv2.SOLVEPNP_EPNP)
    if not found or inl is None or len(inl) < min_inliers:
        return None
    r, _ = cv2.Rodrigues(rvec)
    t_cam_map = np.eye(4)
    t_cam_map[:3, :3], t_cam_map[:3, 3] = r, tvec[:, 0]
    return rel2(pose2(t_map_cam_j), pose2(np.linalg.inv(t_cam_map))), len(inl)


def compose2(a, b) -> np.ndarray:
    """a 座標系裡的平面位姿 b → 外面的座標（rel2 的反運算）。"""
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap(a[2] + b[2])])


def inverse2(a) -> np.ndarray:
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([-(c * a[0] + s * a[1]), s * a[0] - c * a[1], wrap(-a[2])])


def pnp_from_matches(kp_i, pts_j, matches, t_map_cam_j, intr, min_inliers: int = 30):
    """已經比對好的 (i 的特徵索引, j 的特徵索引)：j 有深度的點做 PnP。回傳 (i 相對 j 的平面位姿, 內點數) 或 None。"""
    if len(matches) < min_inliers:
        return None
    p3 = pts_j[matches[:, 1]].astype(np.float64)
    ok = np.isfinite(p3).all(axis=1)
    if ok.sum() < min_inliers:
        return None
    obj, img = p3[ok], np.asarray(kp_i, np.float64)[matches[ok, 0]]
    found, rvec, tvec, inl = cv2.solvePnPRansac(obj, img, intr, None, reprojectionError=3.0, iterationsCount=200,
                                                confidence=0.99, flags=cv2.SOLVEPNP_EPNP)
    if not found or inl is None or len(inl) < min_inliers:
        return None
    r, _ = cv2.Rodrigues(rvec)
    t_cam_map = np.eye(4)
    t_cam_map[:3, :3], t_cam_map[:3, 3] = r, tvec[:, 0]
    return rel2(pose2(t_map_cam_j), pose2(np.linalg.inv(t_cam_map))), len(inl)


def detect_loops(new, older, matcher, intr, top_k: int = 5, min_inliers: int = 30):
    """new 對 older（關鍵幀串列）找迴環：比例測試通過的數量取前 top_k 名、各做 PnP。
    matcher：nav.hamming.RatioMatcher。回傳 [(older 的索引, new 在它座標系的平面位姿, 內點數, 外觀分數)]。"""
    if new.descriptors is None or not older:
        return []
    ms = matcher.match(new.descriptors, [kf.descriptors for kf in older])
    order = sorted(range(len(older)), key=lambda k: -len(ms[k]))[:top_k]
    out = []
    for k in order:
        if len(ms[k]) < min_inliers:
            break
        r = pnp_from_matches(new.keypoints, older[k].points_map, ms[k], older[k].t_map_cam, intr, min_inliers)
        if r is not None:
            out.append((k, r[0], r[1], len(ms[k])))
    return out


def cycle_error(poses, a, b) -> tuple[float, float]:
    """兩條迴環邊 a、b = (i, j, i 在 j 座標系的量測)：j_a → i_a（迴環）→ i_b（VIO）→ j_b（迴環反向），和 j_a → j_b（VIO）比，
    回傳閉合誤差 (m, 度)。兩條都對時只差兩段短 VIO 的漂移。"""
    xi = compose2(poses[a[1]], a[2])
    xi_b = compose2(xi, rel2(poses[a[0]], poses[b[0]]))
    xj_b = compose2(xi_b, inverse2(b[2]))
    e = rel2(poses[b[1]], xj_b)
    return math.hypot(e[0], e[1]), abs(math.degrees(e[2]))


def loop_support(poses, edges, win: int = 3, max_m: float = 0.15, max_deg: float = 3.0) -> list[int]:
    """每條迴環邊 (i, j, 量測)：i、j 各前後 win 個關鍵幀內，另有幾條（i 不同的）邊和它串成一圈閉合誤差在門檻內。"""
    sup = []
    for a in edges:
        n = 0
        for b in edges:
            if b is a or b[0] == a[0] or abs(b[0] - a[0]) > win or abs(b[1] - a[1]) > win:
                continue
            em, ed = cycle_error(poses, a, b)
            n += em <= max_m and ed <= max_deg
        sup.append(n)
    return sup


def optimize(poses0: np.ndarray, edges, fixed: int = 0, max_iter: int = 100) -> np.ndarray:
    """edges：(i, j, j 在 i 座標系的量測, 權重 (3,))。回傳優化後的平面位姿（fixed 節點不動）。

    最小化 Σ ln(1 + r²)（加權殘差的每個分量，Cauchy 損失，和 050 的 scipy least_squares(loss="cauchy", f_scale=1) 同一個目標）：
    稀疏 Levenberg–Marquardt，Cauchy 用 IRLS 權重 1 / (1 + r²)，解析雅可比、每步直接解稀疏方程。
    050 的逐邊迴圈 + 稠密數值微分在實車第 3 輪（280 個關鍵幀）要 34 s，離線建圖播完時還沒解完；這裡 < 1 s，結果差 < 1 mm（更新紀錄 081）。"""
    free = np.array([k for k in range(len(poses0)) if k != fixed], int)
    col = np.full(len(poses0), -1)
    col[free] = np.arange(len(free))
    ii = np.array([e[0] for e in edges], int)
    jj = np.array([e[1] for e in edges], int)
    meas = np.array([e[2] for e in edges], float).reshape(-1, 3)
    w = np.array([e[3] for e in edges], float).reshape(-1, 3)
    n_e, n_x = len(edges), 3 * len(free)

    def unpack(x):
        p = poses0.copy()
        p[free] = x.reshape(-1, 3)
        return p

    def resid(x):
        p = unpack(x)
        a, b = p[ii], p[jj]
        c, s = np.cos(a[:, 2]), np.sin(a[:, 2])
        dx, dy = b[:, 0] - a[:, 0], b[:, 1] - a[:, 1]
        e = np.column_stack([c * dx + s * dy - meas[:, 0], -s * dx + c * dy - meas[:, 1],
                             (b[:, 2] - a[:, 2] - meas[:, 2] + math.pi) % (2 * math.pi) - math.pi])
        return (e * w).ravel()

    def jac(x):
        p = unpack(x)
        a, b = p[ii], p[jj]
        c, s = np.cos(a[:, 2]), np.sin(a[:, 2])
        dx, dy = b[:, 0] - a[:, 0], b[:, 1] - a[:, 1]
        one = np.ones(n_e)
        rows, cols, vals = [], [], []
        # (殘差分量, 節點, 節點變數, 偏導數)：r_xy = R(−θa)(pb − pa) − m、r_θ = θb − θa − mθ
        for r, node, k, v in ((0, ii, 0, -c), (0, ii, 1, -s), (0, ii, 2, -s * dx + c * dy),
                              (1, ii, 0, s), (1, ii, 1, -c), (1, ii, 2, -c * dx - s * dy), (2, ii, 2, -one),
                              (0, jj, 0, c), (0, jj, 1, s), (1, jj, 0, -s), (1, jj, 1, c), (2, jj, 2, one)):
            m = col[node] >= 0
            rows.append(3 * np.flatnonzero(m) + r)
            cols.append(3 * col[node][m] + k)
            vals.append((v * w[:, r])[m])
        return csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(3 * n_e, n_x))

    x = poses0[free].ravel().astype(float)
    r = resid(x)
    cost = np.log1p(r * r).sum()
    lam = 1e-4
    for _ in range(max_iter):
        J = jac(x)
        irls = 1.0 / (1.0 + r * r)
        h = (J.T @ J.multiply(irls[:, None])).tocsc()
        g = J.T @ (irls * r)
        d = h.diagonal() + 1e-12
        while True:
            step = spsolve((h + diags(lam * d)).tocsc(), -g)
            r_new = resid(x + step)
            cost_new = np.log1p(r_new * r_new).sum()
            if cost_new <= cost:
                break
            lam *= 10.0
            if lam > 1e10:
                return unpack(x)
        x, r, done = x + step, r_new, cost - cost_new <= 1e-10 * max(cost, 1.0)
        cost = cost_new
        lam = max(lam / 10.0, 1e-12)
        if done or np.abs(step).max() < 1e-9:
            break
    return unpack(x)


def lap_graph(keyframes, intr, last_pose=None, last_corrected=None, origin_index: int = 0, min_gap_m: float = 3.0,
              max_dist_m: float = 1.5, max_angle_deg: float = 45.0, extra_edges=(), support: dict | None = None,
              vio_gate: bool = True, breaks=(), break_weight: float = 1e-3, loop_scale: float = 1.0,
              close_scale: float = 1.0, odom_scale: float = 1.0, abs_edges=()):
    """建圖圈的位姿圖：keyframes 有 t_map_cam、keypoints、descriptors、points_map、traveled。
    last_pose / last_corrected：迴環量測那一幀修正前後的平面位姿；None 表示沒有迴環量測（沒回到起點），只用途中的迴環邊。
    extra_edges：外觀迴環 [(i, j, i 在 j 座標系的量測)]（detect_loops），要通過 loop_support（support 是它的參數，
    另加 min_support）才用；VIO 位置篩選找到的邊也可以當支持。
    vio_gate：也照 050 的方式找迴環（VIO 認為位置接近、朝向相近的配對都做 PnP，內點 ≥ 30）。模擬 148 圈：這樣找的 877 條錯 12 條、
    最差一圈 0.56 m；外觀前 5 名 + 內點 ≥ 100 + 支持 ≥ 1 的 772 條錯 11 條、最差 0.25 m，兩者合用錯 22 條、最差 0.56 m（更新紀錄 081）。
    breaks（092）：關鍵幀索引 k，表示 k−1 → k 之間 VIO 失效後重新錨定過（錨點可能錯好幾公尺），這條相鄰邊的權重乘 break_weight，
    讓迴環量到的誤差落在這個跳點，而不是平均攤到整圈。12-08 實車：起步誤判失效後用失效前的位姿接續、差約 1.9 m，
    終點對起點量到 1.92 m 並攤到整圈，中段貼紙位置差從 0.31 m 變成 0.54 m（更新紀錄 092）。
    loop_scale / close_scale（120）：途中迴環邊 / 終點對起點邊的權重倍數（1 = 081 起的 [3, 3, 9]）。
    odom_scale（121）：相鄰邊（VIO）平移量的倍數（深度估的尺度，1 = 不改）。
    abs_edges（121）：另外直接加入的邊 [(i, j, j 在 i 座標系的量測, 權重 (3,))]（例如相近關鍵幀深度 PnP 的公制量測），不做支持檢查。
    回傳 (優化後的平面位姿（關鍵幀 [+ 最後一幀]）, 迴環邊數)。"""
    close = last_pose is not None
    poses0 = np.array([pose2(kf.t_map_cam) for kf in keyframes] + ([last_pose] if close else []))
    n = len(keyframes)
    edges = []
    for k in range(len(poses0) - 1):
        dist = max(float(np.hypot(*(poses0[k + 1, :2] - poses0[k, :2]))), 0.05)
        info = np.array([1.0, 1.0, 3.0]) / math.sqrt(dist / 0.3)
        if k + 1 in breaks:
            info = info * break_weight
        m = rel2(poses0[k], poses0[k + 1])
        m[:2] *= odom_scale
        edges.append((k, k + 1, m, info))
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    gated = []
    for i in range(n if vio_gate else 0):
        for j in range(n):
            if abs(keyframes[i].traveled - keyframes[j].traveled) < min_gap_m:
                continue
            if (np.hypot(*(poses0[i, :2] - poses0[j, :2])) > max_dist_m
                    or abs(wrap(poses0[i, 2] - poses0[j, 2])) > math.radians(max_angle_deg)):
                continue
            r = pnp_relative(keyframes[i].keypoints, keyframes[i].descriptors, keyframes[j].descriptors,
                             keyframes[j].points_map, keyframes[j].t_map_cam, intr, matcher)
            if r is not None:
                gated.append((i, j, r[0]))
    loops = list(gated)
    extra = [e for e in extra_edges if not any(g[0] == e[0] and g[1] == e[1] for g in gated)]
    if extra:
        cfg = dict(support or {})
        min_support = cfg.pop("min_support", 1)
        pool = gated + extra
        sup = loop_support(poses0, pool, **cfg)[len(gated):]
        loops += [e for e, s in zip(extra, sup) if s >= min_support]
    edges += [(j, i, m, np.array([3.0, 3.0, 9.0]) * loop_scale) for i, j, m in loops]
    edges += list(abs_edges)
    if close:
        edges.append((origin_index, n, rel2(poses0[origin_index], last_corrected), np.array([3.0, 3.0, 9.0]) * close_scale))
    return optimize(poses0, edges, fixed=origin_index), len(loops)


def depth_odom_edges(keyframes, intr, lo_m: float = 0.6, hi_m: float = 2.0, min_inliers: int = 40, max_yaw_deg: float = 5.0,
                     weight: float = 3.0, breaks=()):
    """121：相近關鍵幀的公制位移邊。每個關鍵幀 k 往後找第一個走過 lo_m–hi_m 的 m，m 的特徵對 k 的深度 3D 點（points_map）做 PnP，
    量到的是有深度尺度的相對位姿；和 VIO 的航向差超過 max_yaw_deg 或 VIO 位移 < 0.3 m 的不用，跨過 breaks（失效重新錨定處）的也不用。
    回傳 lap_graph 的 abs_edges [(k, m, m 在 k 座標系的量測, 權重)]。
    VIO 短距離位移有抖動（rs20_A3 建圖紀錄路徑長是真值的 1.08–1.14 倍），所以不用整圈一個尺度，直接當邊（更新紀錄 121）。"""
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    poses = [pose2(kf.t_map_cam) for kf in keyframes]
    bset = set(breaks)
    out = []
    for k in range(len(keyframes)):
        for m in range(k + 1, len(keyframes)):
            d = keyframes[m].traveled - keyframes[k].traveled
            if d > hi_m or m in bset:
                break
            if d < lo_m:
                continue
            r = pnp_relative(keyframes[m].keypoints, keyframes[m].descriptors, keyframes[k].descriptors,
                             keyframes[k].points_map, keyframes[k].t_map_cam, intr, matcher, min_inliers)
            if r is None:
                continue
            v = rel2(poses[k], poses[m])
            if abs(wrap(r[0][2] - v[2])) > math.radians(max_yaw_deg) or math.hypot(v[0], v[1]) < 0.3:
                continue
            out.append((k, m, r[0], np.array([weight, weight, 3.0 * weight])))
            break
    return out


def interpolate_corrections(stamps: np.ndarray, corrections: np.ndarray, t: float) -> np.ndarray:
    """依時間戳在節點的修正量 (tx, ty, yaw) 之間線性內插；範圍外用最近的。"""
    yaw = np.unwrap(corrections[:, 2])
    return np.array([np.interp(t, stamps, corrections[:, 0]), np.interp(t, stamps, corrections[:, 1]),
                     wrap(float(np.interp(t, stamps, yaw)))])


def correction_matrix2(c) -> np.ndarray:
    """(tx, ty, yaw) → 4×4，左乘到 map 座標。"""
    m = np.eye(4)
    co, si = math.cos(c[2]), math.sin(c[2])
    m[:2, :2] = [[co, -si], [si, co]]
    m[:2, 3] = c[:2]
    return m
