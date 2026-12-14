"""121：建圖圈位姿圖加「絕對」約束的離線評估（同一份 lap_keyframes.pkl / lap_records.npz / truth.tum 重跑位姿圖）。

變體：
  base      ：和即時一樣（lap_graph 預設，posegraph_weight_sweep 的 1/1）
  scale     ：方向二，相近關鍵幀（走過 0.6–2 m）用深度 3D 點做 PnP 得公制位移（nav/posegraph.depth_odom_edges），整圈的 |PnP| / |VIO| 當尺度乘到相鄰邊（odom_scale）
  pnp       ：方向二，上面那些 PnP 量測直接當位姿圖的邊（abs_edges）
  scan      ：方向一，迴環修正後位姿相近（< 1 m）、走過距離差 ≥ 3 m 的關鍵幀對，用兩邊附近幾幀深度的障礙點做 2D 掃描比對，當迴環邊
  scan+scale、scan+pnp：合用
誤差：迴環修正後的建圖紀錄 base xy 對 truth.tum 的中位 / 90%；相似轉換（Umeyama，含尺度）的尺度與對齊後中位。
用法：.pixi/envs/default/bin/python tools/lap_abs_eval.py <輸出.jsonl> <run 目錄>... [--depth-scale 1.05]（模擬深度乘一個比例，看深度有偏差時的影響）"""
import argparse, json, math, pickle, sys
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from nav.posegraph import depth_odom_edges, lap_graph, pose2, rel2, correction2, compose2, pnp_relative, correction_matrix2, interpolate_corrections, wrap
from nav.slam_tf_bridge import partial_loop_correction
from eval_nav_map_relative import corrected_record_xy, load_tum
from mapping.occupancy import GridSpec
from mapping.scan_match import LikelihoodField, ScanMatchParams, match, scan_points, transform

RECORD_STRIDE = 4
SP = ScanMatchParams(stride=2, max_range=1.5, max_shift=0.3, max_deg=6.0)


def umeyama2(a, b):
    """b ≈ s R a + t，回傳 (s, 對齊後誤差)。"""
    ma, mb = a.mean(0), b.mean(0); A, B = a - ma, b - mb
    U, D, Vt = np.linalg.svd(B.T @ A / len(a)); S = np.eye(2)
    if np.linalg.det(U @ Vt) < 0: S[1, 1] = -1
    R = U @ S @ Vt; s = np.trace(np.diag(D) @ S) / (A ** 2).sum(1).mean()
    return float(s), np.linalg.norm(b - (s * (R @ A.T).T + mb), axis=1)


def metrics(xy, g):
    e = np.linalg.norm(g - xy, axis=1); s, es = umeyama2(xy, g)
    return dict(med=float(np.median(e)), p90=float(np.percentile(e, 90)), sim_scale=s, sim_med=float(np.median(es)))


def node_xy(kfs, L, p0, last, opt, z, t):
    nodes = [[k.stamp, *correction2(p0[i], opt[i])] for i, k in enumerate(kfs)] + [[L["stamp"], *correction2(last, opt[-1])]]
    return corrected_record_xy(z["xy"], z["dist"], t, {"keyframes": nodes}), np.array(nodes)


def scan_edges(kfs, opt, nodes, z, t, gap_m=3.0, near_m=1.0, sub_m=0.75, q_m=0.3):
    """方向一：迴環修正後（opt）位置相近、走過距離差 ≥ gap_m 的關鍵幀對 (i, j)。j 附近 ±sub_m 的深度紀錄（用修正後位姿）做參考圖，
    i 附近 ±q_m 的紀錄做掃描，比對結果把 i 的位姿修正後當成 i 在 j 座標系的量測。"""
    intr = np.asarray(z["intrinsics"], float) / RECORD_STRIDE
    dist = np.asarray(z["dist"], float); depth = z["depth"]; T = z["t_map_cam"]
    corr = [correction_matrix2(interpolate_corrections(nodes[:, 0], nodes[:, 1:], s)) for s in t]
    cache = {}
    def pts(idx):
        if idx not in cache:
            cache[idx] = scan_points(depth[idx].astype(np.float32), intr, corr[idx] @ T[idx], SP)
        return cache[idx]
    trav = np.array([k.traveled for k in kfs]); kd = np.interp([k.stamp for k in kfs], t, dist)
    out = []
    for i in range(len(kfs)):
        best = None
        for j in range(len(kfs)):
            if trav[i] - trav[j] < gap_m or np.hypot(*(opt[i, :2] - opt[j, :2])) > near_m: continue
            d = np.hypot(*(opt[i, :2] - opt[j, :2]))
            if best is None or d < best[1]: best = (j, d)
        if best is None: continue
        j = best[0]
        ref = np.concatenate([pts(r) for r in np.flatnonzero(np.abs(dist - kd[j]) <= sub_m)] or [np.zeros((0, 2))])
        qry = np.concatenate([pts(r) for r in np.flatnonzero(np.abs(dist - kd[i]) <= q_m)] or [np.zeros((0, 2))])
        if len(ref) < 50 or len(qry) < 30: continue
        lo = np.minimum(ref.min(0), qry.min(0)) - 0.6; size = np.ceil((np.maximum(ref.max(0), qry.max(0)) + 0.6 - lo) / 0.05).astype(int)
        spec = GridSpec(0.05, tuple(lo), (int(size[0]), int(size[1])))
        occ = np.zeros((size[1], size[0]), bool); ij = spec.world_to_cell(ref); occ[ij[:, 0], ij[:, 1]] = True
        f = LikelihoodField(occ, spec, SP.sigma)
        r = match(f, qry, opt[i, :2], SP)
        if r is None or r.points < 30 or r.inliers < 0.5 * r.points or r.min_drop < 0.05 or r.score <= r.score_zero: continue
        p_new = _corr_pose(opt[i], r)
        out.append((j, i, rel2(opt[j], p_new), r.shift, r.inliers, r.points))
    return out


def _corr_pose(p, r):
    """掃描比對的修正（繞 center = p 的位置旋轉 dyaw、再平移）套到平面位姿 p。"""
    return np.array([p[0] + r.dx, p[1] + r.dy, wrap(p[2] + r.dyaw)])


def run_one(run, depth_scale=1.0, w_pnp=3.0, do_scan=True, lo=0.6, hi=2.0, gap_breaks=False, min_inl=40):
    d = pickle.load(open(run / "lap_keyframes.pkl", "rb")); z = np.load(run / "lap_records.npz"); tr = load_tum(run / "truth.tum")
    L = d["loop"]
    if L.get("open") or "t_map_cam_vio" not in L: return None
    kfs = [SimpleNamespace(**k) for k in d["keyframes"]]
    if depth_scale != 1.0:
        for k in kfs:
            c = k.t_map_cam[:3, 3]; k.points_map = c + depth_scale * (k.points_map - c)
    # 和即時 relocalizer.lap_posegraph 一樣只用 after_recovery。posegraph_weight_sweep（120）沒有 after_recovery 時改用「關鍵幀間隔 > 10 s」，
    # 但建圖圈開頭起步前一定有約 10 s 的間隔，會把第 0→1 條邊斷開，結果和即時不同（更新紀錄 121）；gap_breaks=True 重現那個行為
    breaks = [k for k, kf in enumerate(kfs) if getattr(kf, "after_recovery", False)]
    if gap_breaks and not breaks:
        breaks = [k for k in range(1, len(kfs)) if kfs[k].stamp - kfs[k - 1].stamp > 10]
    extra = [(i, j, np.asarray(m)) for i, j, m, inl in d["loop_edges"] if inl >= 100]
    t = np.asarray(z["stamps"], float); g = tr[np.clip(np.searchsorted(tr[:, 0], t), 0, len(tr) - 1), 1:3]
    last = pose2(L["t_map_cam_vio"]); lc = pose2(partial_loop_correction(L["center"], L["shift_xy"], L["yaw"], 1.0) @ L["t_map_cam_vio"])
    p0 = np.array([pose2(k.t_map_cam) for k in kfs])
    kw = dict(extra_edges=extra, support={"min_support": 1}, vio_gate=False, breaks=breaks)
    res = {"run": run.name, "kf": len(kfs), "breaks": len(breaks)}
    res["live"] = metrics(corrected_record_xy(z["xy"], z["dist"], t, json.loads(str(z["loop"]))), g)
    opt, n = lap_graph(kfs, d["intr"], last, lc, **kw); xy, nodes = node_xy(kfs, L, p0, last, opt, z, t)
    res["base"] = metrics(xy, g); res["nloop"] = n
    # 方向二：深度尺度
    sp = depth_odom_edges(kfs, d["intr"], lo, hi, min_inl, weight=w_pnp, breaks=breaks)
    tk = np.array([[k.stamp] for k in kfs])[:, 0]; ti = np.clip(np.searchsorted(tr[:, 0], tk), 0, len(tr) - 1); gk = tr[ti, 1:3]
    seg = [(k, m) for k, m, *_ in sp]
    if sp:
        mv = np.array([np.hypot(*r[2][:2]) for r in sp if (r[0], r[1]) in seg]); vv = np.array([np.hypot(*rel2(p0[k], p0[m])[:2]) for k, m in seg])
        tv = np.array([np.linalg.norm(gk[m] - gk[k]) for k, m in seg])
        sc = float(mv.sum() / vv.sum()); res["scale_est"] = sc; res["scale_true"] = float(tv.sum() / vv.sum()); res["npnp"] = len(seg)
        o, _ = lap_graph(kfs, d["intr"], last, lc, odom_scale=sc, **kw); res["scale"] = metrics(node_xy(kfs, L, p0, last, o, z, t)[0], g)
        ae = sp
        o, _ = lap_graph(kfs, d["intr"], last, lc, abs_edges=ae, **kw); res["pnp"] = metrics(node_xy(kfs, L, p0, last, o, z, t)[0], g)
    # 方向一：掃描比對邊
    se = scan_edges(kfs, opt, nodes, z, t) if do_scan else []; res["nscan"] = len(se)
    if se:
        # 掃描邊的距離和真值距離差（相機在 base 前方，只看量級）；base_err_med 是同一對用修正前的位姿圖結果
        res["scan_err_med"] = float(np.median([abs(np.linalg.norm(gk[i] - gk[j]) - np.hypot(*m[:2])) for j, i, m, *_ in se]))
        res["base_err_med"] = float(np.median([abs(np.linalg.norm(gk[i] - gk[j]) - np.hypot(*rel2(opt[j], opt[i])[:2])) for j, i, m, *_ in se]))
        res["scan_shift_med"] = float(np.median([e[3] for e in se]))
        ae_s = [(j, i, m, np.array([3.0, 3.0, 9.0])) for j, i, m, *_ in se]
        o, _ = lap_graph(kfs, d["intr"], last, lc, abs_edges=ae_s, **kw); res["scan"] = metrics(node_xy(kfs, L, p0, last, o, z, t)[0], g)
        if sp:
            o, _ = lap_graph(kfs, d["intr"], last, lc, abs_edges=ae_s, odom_scale=sc, **kw); res["scan+scale"] = metrics(node_xy(kfs, L, p0, last, o, z, t)[0], g)
            o, _ = lap_graph(kfs, d["intr"], last, lc, abs_edges=ae_s + ae, **kw); res["scan+pnp"] = metrics(node_xy(kfs, L, p0, last, o, z, t)[0], g)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("runs", nargs="+")
    ap.add_argument("--depth-scale", type=float, default=1.0); ap.add_argument("--w-pnp", type=float, default=3.0)
    ap.add_argument("--no-scan", action="store_true"); ap.add_argument("--gap-breaks", action="store_true"); ap.add_argument("--min-inl", type=int, default=40); ap.add_argument("--lo", type=float, default=0.6); ap.add_argument("--hi", type=float, default=2.0)
    a = ap.parse_args(); f = open(a.out, "w")
    for run in map(Path, a.runs):
        try:
            r = run_one(run, a.depth_scale, a.w_pnp, not a.no_scan, a.lo, a.hi, a.gap_breaks, a.min_inl)
        except Exception as ex:
            print(run.name, type(ex).__name__, ex, file=sys.stderr); continue
        if r is None: continue
        f.write(json.dumps(r) + "\n"); f.flush()
        print(r["run"][:8], "est/true 尺度 %.3f/%.3f" % (r.get("scale_est", np.nan), r.get("scale_true", np.nan)), "掃描邊", r["nscan"],
              " ".join(f"{k} {r[k]['med']:.3f}/{r[k]['p90']:.3f}/s{r[k]['sim_scale']:.3f}" for k in ("live", "base", "scale", "pnp", "scan", "scan+scale", "scan+pnp") if k in r))
