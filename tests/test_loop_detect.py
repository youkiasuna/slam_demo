"""外觀迴環（更新紀錄 081）：nav/posegraph.py 的 pnp_from_matches、loop_support、lap_graph 沒有迴環量測，與 relocalizer 的 lap_posegraph。"""

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nav.posegraph import compose2, cycle_error, inverse2, lap_graph, loop_support, pnp_from_matches, pose2, rel2, wrap  # noqa: E402


def cam_matrix(x, y, yaw):
    """平面位姿 → 4×4（pose2 的反運算，相機軸就用 x 前 y 左 z 上，測試只需要平面）。"""
    m = np.eye(4)
    c, s = math.cos(yaw), math.sin(yaw)
    m[:2, :2] = [[c, -s], [s, c]]
    m[:2, 3] = x, y
    return m


def square_lap(n_side=10, side=3.0, yaw_err_deg=3.0):
    """正方形繞兩圈的真值與 VIO（每個轉角航向多偏 yaw_err_deg）。"""
    true = []
    for lap in range(2):
        for k_side in range(4):
            base = [(0, 0), (side, 0), (side, side), (0, side)][k_side]
            yaw = k_side * math.pi / 2
            for k in range(n_side):
                d = side * k / n_side
                true.append(np.array([base[0] + d * math.cos(yaw), base[1] + d * math.sin(yaw), wrap(yaw)]))
    true = np.array(true)
    est = [true[0].copy()]
    for k in range(len(true) - 1):
        m = rel2(true[k], true[k + 1])
        if (k + 1) % n_side == 0:
            m[2] += math.radians(yaw_err_deg)
        est.append(compose2(est[-1], m))
    return true, np.array(est)


def test_compose_inverse_roundtrip():
    a, b = np.array([1.0, -2.0, 0.7]), np.array([0.3, 0.4, -2.0])
    assert np.allclose(rel2(a, compose2(a, b)), b)
    assert np.allclose(compose2(a, inverse2(a)), 0.0, atol=1e-12)


def test_pnp_from_matches_recovers_relative_pose():
    """j 的 3D 點（map）投影到 i 的相機，比對好的索引做 PnP：回傳 i 在 j 座標系的平面位姿。"""
    rng = np.random.default_rng(0)
    intr = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    # 光學座標（z 前）：相機繞 map 的 z 軸轉 yaw，光學軸指向水平
    def optical(x, y, yaw):
        base = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)   # 光學 → 車身（x 前 y 左 z 上）的旋轉
        m = np.eye(4)
        c, s = math.cos(yaw), math.sin(yaw)
        m[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ base
        m[:3, 3] = x, y, 0.1
        return m
    t_j, t_i = optical(0.0, 0.0, 0.2), optical(0.4, -0.3, 0.45)
    pts = np.column_stack([rng.uniform(2.0, 4.0, 200), rng.uniform(-1.5, 1.5, 200), rng.uniform(-0.5, 1.0, 200)])
    cam_i = (pts - t_i[:3, 3]) @ t_i[:3, :3]
    uv = (cam_i / cam_i[:, 2:3]) @ intr.T
    ok = (cam_i[:, 2] > 0.5) & (uv[:, 0] > 0) & (uv[:, 0] < 640) & (uv[:, 1] > 0) & (uv[:, 1] < 480)
    pts_j, kp_i = pts[ok], uv[ok, :2]
    matches = np.column_stack([np.arange(len(kp_i)), np.arange(len(kp_i))])
    res = pnp_from_matches(kp_i, pts_j, matches, t_j, intr)
    assert res is not None and res[1] >= 0.9 * len(kp_i)
    assert np.allclose(res[0], rel2(pose2(t_j), pose2(t_i)), atol=1e-3)
    # 沒有深度的點不算：只剩 10 點時不到 min_inliers
    pts_nan = pts_j.copy()
    pts_nan[10:] = np.nan
    assert pnp_from_matches(kp_i, pts_nan, matches, t_j, intr) is None


def test_loop_support_rejects_isolated_wrong_edge():
    """第二圈一路對第一圈的迴環（真值量測）彼此支持；一條錯 1 m 的邊沒有支持。"""
    true, est = square_lap()
    n_lap = len(true) // 2
    edges = [(n_lap + k, k, rel2(true[k], true[n_lap + k])) for k in range(5, 12)]
    wrong = (n_lap + 25, 8, rel2(true[8], true[n_lap + 25]) + np.array([1.0, 0.0, 0.0]))
    sup = loop_support(est, edges + [wrong])
    assert all(s >= 1 for s in sup[:-1]) and sup[-1] == 0
    # 兩條真的相鄰迴環：閉合誤差只有兩段短 VIO 的漂移
    em, ed = cycle_error(est, edges[0], edges[1])
    assert em < 0.05 and ed < 1.0


def test_lap_graph_without_closure_uses_mid_route_loops():
    """沒有回到起點的迴環量測：只用第二圈對第一圈的途中迴環，第二圈的位置誤差變小；沒有迴環邊時不動。"""
    true, est = square_lap()
    n_lap = len(true) // 2
    kfs = [SimpleNamespace(t_map_cam=cam_matrix(*p), traveled=0.3 * k, keypoints=None, descriptors=None,
                           points_map=np.zeros((0, 3))) for k, p in enumerate(est)]
    extra = [(n_lap + k, k, rel2(true[k], true[n_lap + k])) for k in range(0, n_lap, 2)]
    opt, n_loop = lap_graph(kfs, np.eye(3), extra_edges=extra)
    assert n_loop == len(extra) and len(opt) == len(kfs)
    err_est = np.hypot(*(est[n_lap:, :2] - true[n_lap:, :2]).T)
    err_opt = np.hypot(*(opt[n_lap:, :2] - true[n_lap:, :2]).T)
    assert err_opt.max() < 0.3 * err_est.max()
    same, n0 = lap_graph(kfs, np.eye(3))
    assert n0 == 0 and np.allclose(same, est, atol=1e-6)


def test_relocalizer_open_lap_posegraph_needs_enough_edges():
    """relocalizer.lap_posegraph 沒有迴環量測時：外觀迴環不到 loop_open_min_edges 條不修正；夠了回傳每個關鍵幀的修正。"""
    from nav.relocalizer import Keyframe, Relocalizer
    true, est = square_lap()
    n_lap = len(true) // 2
    kfs = [Keyframe(cam_matrix(*p), None, None, np.zeros((0, 3)), 0.3 * k, float(k), origin=(k == 0)) for k, p in enumerate(est)]
    logs = []
    fake = SimpleNamespace(keyframes=kfs, intr=np.eye(3), cfg={"loop_support_min": 1, "loop_open_min_edges": 2,
                                                               "loop_edge_min_inliers": 100, "loop_vio_gate": False, "loop_depth_edges": False},
                           get_logger=lambda: SimpleNamespace(info=logs.append, warn=logs.append))
    fake.loop_edges = [(kfs[n_lap + 4], kfs[4], rel2(true[4], true[n_lap + 4]), 80)]
    assert Relocalizer.lap_posegraph(fake, None) is None   # 只有一條，也沒有相鄰的支持
    fake.loop_edges = [(kfs[n_lap + k], kfs[k], rel2(true[k], true[n_lap + k]), 80) for k in range(3, 9)]
    assert Relocalizer.lap_posegraph(fake, None) is None   # 內點不到 loop_edge_min_inliers
    fake.loop_edges = [(kfs[n_lap + k], kfs[k], rel2(true[k], true[n_lap + k]), 120) for k in range(3, 9)]
    out = Relocalizer.lap_posegraph(fake, None)
    assert out is not None and len(out) == len(kfs)
    assert out[0][1:] == [0.0, 0.0, 0.0]                 # 起點固定
    moved = np.array([math.hypot(c[1], c[2]) for c in out])
    assert moved[n_lap:].max() > 0.1 and moved[:5].max() < 0.05


def test_sparse_lm_matches_scipy_cauchy():
    """optimize（稀疏 LM + IRLS）和 scipy least_squares(loss="cauchy") 是同一個目標：隨機鏈 + 迴環邊 + 一條錯的邊，解要一樣。"""
    from scipy.optimize import least_squares
    from nav.posegraph import optimize
    rng = np.random.default_rng(3)
    n = 60
    true = [np.zeros(3)]
    for _ in range(n - 1):
        true.append(compose2(true[-1], np.array([0.3, 0.0, rng.normal(0, 0.15)])))
    true = np.array(true)
    est = [true[0].copy()]
    for k in range(n - 1):
        est.append(compose2(est[-1], rel2(true[k], true[k + 1]) + rng.normal(0, [0.01, 0.01, 0.01])))
    est = np.array(est)
    edges = [(k, k + 1, rel2(est[k], est[k + 1]), np.array([1.0, 1.0, 3.0])) for k in range(n - 1)]
    edges += [(j, i, rel2(true[j], true[i]), np.array([3.0, 3.0, 9.0])) for i, j in ((40, 5), (50, 12), (59, 0))]
    edges.append((20, 45, rel2(true[20], true[45]) + np.array([1.5, -1.0, 0.5]), np.array([3.0, 3.0, 9.0])))   # 錯的

    def resid(x):
        p = est.copy()
        p[1:] = x.reshape(-1, 3)
        out = []
        for i, j, m, w in edges:
            e = rel2(p[i], p[j]) - m
            e[2] = wrap(e[2])
            out.append(e * w)
        return np.concatenate(out)

    ref = est.copy()
    ref[1:] = least_squares(resid, est[1:].ravel(), loss="cauchy", f_scale=1.0, xtol=1e-12, ftol=1e-12).x.reshape(-1, 3)
    got = optimize(est, edges, fixed=0)
    assert np.abs(got[:, :2] - ref[:, :2]).max() < 1e-4
    assert np.abs([wrap(a) for a in got[:, 2] - ref[:, 2]]).max() < 1e-4
    assert np.allclose(got[0], est[0])


def test_mapping_lap_waits_for_anchor_before_keyframes():
    """建圖圈重新錨定後 anchor_settle_s 內的深度不查 TF、不存關鍵幀（更新紀錄 084：錨定後第一張深度查到舊錨點配新 VIO 的位姿，
    存成位置差 5.7 m 的關鍵幀，外觀迴環把它連到同一個地方，位姿圖把之後的關鍵幀整段移了 2.3 m）。"""
    from collections import Counter

    from nav.relocalizer import Relocalizer
    published, looked_up = [], []
    fake = SimpleNamespace(
        anchor_pub=SimpleNamespace(publish=published.append), global_mode=True, views=[1], cumulative=np.ones(3),
        since_anchor=1.0, fresh=False, anchor_narrow=False, localizing=False,
        cfg={"anchor_settle_s": 1.0, "nav_kf_window_s": 5.0}, nav_kf_from=-math.inf, nav_kf_until=-1.0,
        last_vio_xy=None, settle_until=-math.inf,
        get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=int(100.5e9))),
        get_logger=lambda: SimpleNamespace(info=lambda *a: None))
    Relocalizer.publish_anchor(fake, np.zeros(2), 0.0, SimpleNamespace(sec=100, nanosec=0))
    assert len(published) == 1 and not fake.global_mode
    assert fake.settle_until == 101.5          # 錨點時間和現在取較晚的 + 1 s

    fake.intr, fake.pending_depth, fake.image_wait_ns, fake.depth_stats = np.eye(3), {}, 0, Counter()
    fake.stamp_ns, fake.log_depth_stats = Relocalizer.stamp_ns, lambda m: None
    fake.camera_pose = lambda m: looked_up.append(m) or None

    def depth_at(sec, nanosec):
        msg = SimpleNamespace(encoding="32FC1", header=SimpleNamespace(stamp=SimpleNamespace(sec=sec, nanosec=nanosec)),
                              data=np.ones((2, 2), np.float32).tobytes(), height=2, width=2, step=8)
        fake.images = {Relocalizer.stamp_ns(msg): SimpleNamespace(data=np.zeros((2, 6), np.uint8).tobytes(), height=2, width=2, step=6)}
        return msg

    Relocalizer.on_depth(fake, depth_at(101, 400_000_000))
    assert fake.depth_stats["等錨點生效"] == 1 and not looked_up
    Relocalizer.on_depth(fake, depth_at(101, 600_000_000))
    assert len(looked_up) == 1                 # 過了等待時間才查 TF
    fake.localizing, fake.settle_until = True, 200.0
    Relocalizer.on_depth(fake, depth_at(101, 700_000_000))
    assert len(looked_up) == 2                 # 導航中不受影響（導航關鍵幀另外等 nav_kf_from）
