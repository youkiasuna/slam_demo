"""drive/：行為模仿資料、單目深度安全層（更新紀錄 072）與自動駕駛的決策（073）。"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drive.depth_safety import (Clearance, FloorFitFilter, Geometry, ScaleFilter, apply_floor_fit, clearance,  # noqa: E402
                                 floor_fit, floor_scale, reactive_command, safe_command)
from drive.policy_data import label_at, split_of, steer_class  # noqa: E402

G = Geometry(fx=490.0, fy=490.0, cx=320.0, cy=240.0, cam_height=0.12, pitch_up=math.radians(3.0))


def synthetic_depth(g: Geometry, wall_m: float | None = None, wall_cols=(260, 380), wall_rows=(0, 380), scale_err=1.47):
    """地板 + 可選的一面牆（前方 wall_m），再乘上模型的尺度誤差。"""
    h, w = 480, 640
    v = np.arange(h, dtype=float)[:, None].repeat(w, 1)
    d = g.floor_depth(v)
    d[~np.isfinite(d)] = 0.0
    if wall_m is not None:
        d[wall_rows[0]:wall_rows[1], wall_cols[0]:wall_cols[1]] = wall_m
    return (d * scale_err).astype(np.float32)


def test_floor_depth_and_scale():
    assert np.isinf(G.floor_depth(np.array([200.0]))[0])                  # 地平線以上
    v = 460.0
    down = (v - 240) / 490 * math.cos(math.radians(3)) - math.sin(math.radians(3))
    assert G.floor_depth(np.array([v]))[0] == pytest.approx(0.12 / down)
    assert floor_scale(synthetic_depth(G), G) == pytest.approx(1 / 1.47, rel=1e-3)   # 模型偏大 1.47 倍 → 比例 0.68


def test_clearance_sees_wall_in_center_only():
    d = synthetic_depth(G, wall_m=0.5)
    cl = clearance(d, G, scale=1 / 1.47)
    assert cl.center == pytest.approx(0.5, abs=0.05)
    assert cl.left == 2.0 and cl.right == 2.0                               # 地板不算障礙
    free = clearance(synthetic_depth(G), G, scale=1 / 1.47)
    assert free.center == 2.0


def test_scale_filter_rejects_jumps():
    f = ScaleFilter(init=0.68, alpha=0.5)
    assert f.update(0.70) == pytest.approx(0.69)
    assert f.update(2.0) == pytest.approx(0.69)       # 下方被擋住時算出的離譜比例不採用
    assert f.update(None) == pytest.approx(0.69)


def test_reactive_and_safe_commands():
    v, w, _ = reactive_command(Clearance(left=2.0, center=2.0, right=2.0, scale=0.68))
    assert v > 0 and w == 0
    v, w, _ = reactive_command(Clearance(left=1.5, center=0.6, right=0.4, scale=0.68))
    assert 0 < v < 0.2 and w > 0                        # 變近：邊走邊往較空的左邊轉
    v, w, _ = reactive_command(Clearance(left=0.3, center=0.2, right=1.0, scale=0.68))
    assert v == 0 and w < 0                             # 太近：原地往右轉
    assert safe_command(0.2, 0.0, Clearance(2.0, 0.2, 0.5, 0.68)) == (0.0, 0.5, True)
    assert safe_command(0.2, 0.4, Clearance(2.0, 1.0, 0.5, 0.68)) == (0.2, 0.4, False)


def test_policy_labels():
    assert [steer_class(w, 0.15) for w in (0.5, 0.1, -0.1, -0.2)] == [0, 1, 1, 2]
    cmd_t, cmd = [10.0, 10.05, 11.0], [(0.25, 0.0), (0.25, 0.5), (0.0, 0.0)]
    assert label_at(9.9, cmd_t, cmd, delay=0.2) == (0.25, 0.5)             # 9.9 + 0.2 = 10.1 → 10.05 那筆
    assert label_at(10.4, cmd_t, cmd, delay=0.2) is None                   # 10.6 時最新的是 0.55 s 前：遙控沒在發布
    assert split_of(10.0, 0.0, 20.0, 5) == "train" and split_of(85.0, 0.0, 20.0, 5) == "val"


def test_safe_command_side_and_turn_rate():
    cl = Clearance(left=0.3, center=0.2, right=1.0, scale=0.68)
    assert safe_command(0.2, 0.0, cl, w_turn=0.4) == (0.0, -0.4, True)         # 預設轉向較空的一側（這裡是右）
    assert safe_command(0.2, 0.0, cl, side=1.0) == (0.0, 0.5, True)            # 給定方向（被擋住期間固定）


def test_steer_smoother_needs_several_frames_and_margin():
    """自動駕駛（073）：單張畫面的判斷不會馬上換類別；接近平手時維持原本的類別。"""
    from drive.autopilot import SteerSmoother
    sm = SteerSmoother(ema_s=0.3, margin=0.15)
    assert sm.update(0.0, [0.1, 0.8, 0.1]) == 1
    assert sm.update(1 / 15, [0.9, 0.05, 0.05]) == 1          # 一張說左：還是直
    cls = [sm.update(i / 15, [0.9, 0.05, 0.05]) for i in range(2, 15)]
    assert cls[-1] == 0 and cls.index(0) >= 2                  # 連續幾張說左才換
    tie = SteerSmoother(ema_s=0.0, margin=0.15)
    tie.update(0.0, [0.3, 0.4, 0.3])
    assert tie.update(0.1, [0.45, 0.35, 0.2]) == 1             # 左只多 0.10 < margin：維持直走


def test_autopilot_depth_guard():
    """模型說直走、前方中間太近 → 原地轉（方向固定）；要比 stop_m 再遠 release_m 才放行；模型自己說轉彎時照模型轉。"""
    from drive.autopilot import AutoPilot, PilotConfig
    probs = {"p": [0.05, 0.9, 0.05]}
    wall = {"m": None}
    ap = AutoPilot(lambda bgr: (int(np.argmax(probs["p"])), np.array(probs["p"])),
                   lambda rgb: synthetic_depth(G, wall_m=wall["m"]), G,
                   PilotConfig(v_fwd=0.15, turn_w=0.5, stop_m=0.35, release_m=0.1))
    img = np.zeros((480, 640, 3), np.uint8)
    d = ap.step(0.0, img)
    assert (d.v, d.w, d.blocked) == (0.15, 0.0, False) and d.clearance.center == 2.0
    assert d.floor == pytest.approx((1.47, 0.0), abs=0.02)        # 模型乘 1.47 = 逆深度 a 1.47、b 0
    wall["m"] = 0.3
    d = ap.step(0.1, img)
    assert (d.v, d.w, d.blocked) == (0.0, 0.5, True)
    wall["m"] = 0.4                                              # 0.4 < 0.35 + 0.1：還不放行
    assert ap.step(0.2, img).blocked
    wall["m"] = 0.5
    d = ap.step(0.3, img)
    assert (d.v, d.w, d.blocked) == (0.15, 0.0, False)
    wall["m"], probs["p"] = 0.3, [0.0, 0.0, 1.0]
    ap.reset()
    d = ap.step(0.4, img)
    assert (d.cls, d.v, d.w, d.blocked) == (2, 0.0, -0.5, False)
    assert set(d.as_dict()) >= {"v", "w", "cls", "p_smooth", "clearance", "blocked"}


def test_run_gate_deadman_stale_and_time_limit():
    from drive.autopilot import RunGate
    g = RunGate(enable_timeout=0.5, max_run_s=2.0, stale_s=0.5)
    assert g.update(0.0) == ("idle", False)
    g.on_frame(0.0)
    g.on_enable(True, 0.0)
    assert g.update(0.05) == ("running", False)
    assert g.remaining(1.05) == pytest.approx(1.0)
    g.on_enable(True, 0.4)
    assert g.update(0.6) == ("stale", False)                    # 畫面 0.6 s 沒更新：送 0
    g.on_frame(0.65)
    g.on_enable(True, 0.65)
    assert g.update(0.7) == ("running", False)
    assert g.update(1.2) == ("idle", True)                      # 0.55 s 沒收到啟用訊號：停、送一次 0
    g.on_enable(True, 1.3)
    g.on_frame(1.3)
    assert g.update(1.3) == ("running", False)                  # 重新計時
    g.on_enable(True, 3.0)
    g.on_frame(3.0)
    assert g.update(3.4) == ("done", True)                      # 跑滿 2 s
    g.on_enable(True, 3.5)
    g.on_frame(3.5)
    assert g.update(3.5) == ("done", False)                     # 一直按著也不會再開
    g.on_enable(False, 3.6)
    assert g.update(3.6) == ("idle", False)
    g.on_enable(True, 3.7)
    g.on_frame(3.7)
    assert g.update(3.7) == ("running", False)


def test_floor_fit_undoes_far_compression():
    """073：模型把遠處壓縮（逆深度 1/模型 = (1/真實 + 1)/2，即 a 2、b −1）時，單一比例會把 0.8 m 左右的地板當成障礙；
    逆深度兩參數擬合後地板不算障礙，牆的距離也對。下方中間被近處的箱子擋住幾列時照樣擬合得出來。"""
    true = synthetic_depth(G, scale_err=1.0)
    true[:300, 300:340] = 0.9                                         # 前方 0.9 m 的細柱子（中區）
    with np.errstate(divide="ignore"):
        model = np.where(true > 0, 1.0 / ((1.0 / np.maximum(true, 1e-6) + 1.0) / 2.0), 0.0).astype(np.float32)
    old = clearance(model, G, floor_scale(model, G))
    assert old.center < 0.9 and old.left < 2.0                       # 舊的單一比例：地板被當成障礙
    ab = floor_fit(model, G)
    assert ab == pytest.approx((2.0, -1.0), abs=0.02)
    cl = clearance(apply_floor_fit(model, *ab), G, 1.0)
    assert cl.center == pytest.approx(0.9, abs=0.05) and cl.left == 2.0 and cl.right == 2.0
    occluded = model.copy()
    occluded[330:400, 250:400] = 1.0 / ((1.0 / 0.6 + 1.0) / 2.0)    # 0.6 m 的箱子擋住一部分地板列
    assert floor_fit(occluded, G) == pytest.approx((2.0, -1.0), abs=0.05)
    assert apply_floor_fit(np.array([0.0, 10.0]), 2.0, -1.0).tolist() == [0.0, 0.0]   # 無效 / 超出範圍 → 0


def test_floor_fit_filter():
    f = FloorFitFilter(init=(1.8, -0.8), alpha=0.5, max_rel=0.25, reset_after=3)
    assert f.update(None) == (1.8, -0.8)
    assert f.update((2.0, -1.0)) == (2.0, -1.0)                       # 第一次擬合直接採用
    assert f.update((2.2, -1.0)) == pytest.approx((2.1, -1.0))
    for _ in range(3):
        assert f.update((5.0, 0.0)) == pytest.approx((2.1, -1.0))     # 差太多：不採用
    assert f.update((5.0, 0.0)) == (5.0, 0.0)                         # 連續 3 張都不採用：改採新的
