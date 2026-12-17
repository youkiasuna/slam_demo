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


def test_autopilot_approach_distance():
    """074 接近距離：前方空時模型說轉彎也直走；進到 approach_m 內才照模型轉、方向固定到前方比 approach_m + release_m 遠。"""
    from drive.autopilot import AutoPilot, PilotConfig
    probs = {"p": [0.9, 0.05, 0.05]}
    wall = {"m": None}
    ap = AutoPilot(lambda bgr: (int(np.argmax(probs["p"])), np.array(probs["p"])),
                   lambda rgb: synthetic_depth(G, wall_m=wall["m"]), G,
                   PilotConfig(v_fwd=0.15, turn_w=0.5, ema_s=0.0, stop_m=0.35, release_m=0.1, approach_m=0.6))
    img = np.zeros((480, 640, 3), np.uint8)
    d = ap.step(0.0, img)
    assert (d.cls, d.v, d.w, d.held) == (0, 0.15, 0.0, True)       # 模型說左、前方空：直走
    wall["m"] = 0.5
    d = ap.step(0.1, img)
    assert (d.v, d.w, d.held) == (0.0, 0.5, False)                   # 0.6 m 內：照模型往左轉
    probs["p"] = [0.05, 0.05, 0.9]
    wall["m"] = 0.65                                                 # 模型改說右、前方 0.65 < 0.7：繼續往左
    d = ap.step(0.2, img)
    assert d.cls == 2 and (d.v, d.w) == (0.0, 0.5)
    wall["m"] = 0.8
    d = ap.step(0.3, img)
    assert (d.v, d.w, d.held) == (0.15, 0.0, True)                   # 夠空了：直走
    probs["p"] = [0.05, 0.9, 0.05]
    wall["m"] = 0.5
    d = ap.step(0.4, img)
    assert (d.v, d.w, d.blocked) == (0.15, 0.0, False)               # 近了但模型說直走：照走
    wall["m"] = 0.3
    d = ap.step(0.5, img)
    assert d.v == 0.0 and d.blocked                                  # 0.35 m 內安全層接手


def test_clearance_zones_follow_car_centre_not_camera():
    """074：鏡頭在中線左邊 6.5 cm。車身右緣前方 0.5 m 的柱子要算在中區（以鏡頭為中心時會被分到右區）。"""
    import dataclasses
    g = dataclasses.replace(G, lat_offset=0.065)
    d = synthetic_depth(G, scale_err=1.0)
    z = 0.5
    u_right_edge = int(G.cx + (0.065 + 0.075) / z * G.fx)          # 車身座標 y = −0.075（右緣內 5 mm）
    d[:300, u_right_edge - 3:u_right_edge + 3] = z
    assert clearance(d, G, 1.0).center == 2.0 and clearance(d, G, 1.0).right < 0.6    # 舊算法：右區
    cl = clearance(d, g, 1.0)
    assert cl.center == pytest.approx(0.5, abs=0.05) and cl.right == 2.0


def test_pick_side_stuck_and_coast():
    from drive.autopilot import AutoPilot, PilotConfig, StuckDetector, coast
    ap = AutoPilot(None, cfg=PilotConfig(side_min_m=0.3))
    assert ap.pick_side(-1.0, Clearance(left=1.0, center=0.5, right=0.25, scale=1.0)) == 1.0   # 右邊 0.25 m 有東西：改往左
    assert ap.pick_side(-1.0, Clearance(left=0.2, center=0.5, right=0.25, scale=1.0)) == -1.0  # 左邊更近：照原本
    assert ap.pick_side(1.0, Clearance(left=0.5, center=0.5, right=0.2, scale=1.0)) == 1.0
    rng = np.random.default_rng(0)
    sd = StuckDetector(thresh=4.0, lag_s=0.5, min_fwd_s=0.6, need=3)
    moving = [sd.update(i / 10, rng.uniform(0, 255, (60, 80)), True) for i in range(20)]
    assert not any(moving)                                           # 畫面一直在變：沒卡住
    still = np.full((60, 80), 120.0)
    res = [sd.update(2.0 + i / 10, still + rng.normal(0, 1, still.shape), True) for i in range(12)]
    assert not res[4] and any(res)                                   # 畫面不動 0.5 s 以上、連續 3 張才判定
    assert not sd.update(3.5, still, False)                          # 沒在往前：不判定
    assert coast(0.15, 0.0, 0.5, 0.3, 0.35) == (0.15, 0.0)           # 0.5 − 0.045 > 0.35：繼續
    assert coast(0.15, 0.0, 0.4, 0.5, 0.35) == (0.0, 0.0)            # 0.4 − 0.075 < 0.35：停
    assert coast(0.0, 0.5, 0.2, 1.0, 0.35) == (0.0, 0.5)             # 原地轉不受影響


def test_spin_pulser_and_inactive_stuck():
    from drive.autopilot import AutoPilot, PilotConfig, SpinPulser
    sp = SpinPulser(on_s=0.3, off_s=0.4)
    out = [sp.apply(i * 0.05, 0.0, 0.5) for i in range(15)]
    assert [w for _, w in out] == [0.5] * 6 + [0.0] * 8 + [0.5]          # 轉 0.3 s、停 0.4 s、再轉
    assert sp.apply(0.75, 0.15, 0.0) == (0.15, 0.0)                     # 直走不受影響
    assert sp.apply(0.80, 0.0, -0.5) == (0.0, -0.5)                     # 換方向重新計時
    assert SpinPulser(0.3, 0.0).apply(5.0, 0.0, 0.5) == (0.0, 0.5)      # off 0 = 連續轉
    probs = np.array([0.05, 0.9, 0.05])
    ap = AutoPilot(lambda bgr: (1, probs), cfg=PilotConfig(v_fwd=0.15))
    img = np.full((480, 640, 3), 100, np.uint8)
    ap.set_active(False)
    assert not any(ap.step(i / 10, img).stuck for i in range(30))       # 待命：畫面不動不算卡住
    ap.set_active(True)
    assert any(ap.step(3.0 + i / 10, img).stuck for i in range(20))     # 真的在開、畫面不動 → 卡住


def test_autopilot_side_near_overrides_straight(monkeypatch):
    """142：前方空但一側太近時不再強制直走，照模型轉，而且不會轉向近的那一側。"""
    import drive.autopilot as A

    probs = {"p": [0.05, 0.05, 0.9]}   # 模型說右
    pilot = A.AutoPilot(lambda bgr: (int(np.argmax(probs["p"])), np.array(probs["p"])), None, G,
                        A.PilotConfig(approach_m=0.6, side_near_m=0.45))
    near_left = A.Clearance(left=0.3, center=2.0, right=2.0, scale=1.0)
    assert pilot.approach(0.0, -0.5, 2, near_left) == (0.0, -0.5, False)
    pilot.turn_side = None
    assert pilot.approach(0.0, 0.5, 0, near_left) == (0.0, -0.5, False)     # 模型說左（近的那側）→ 改轉右
    pilot.turn_side = None
    assert pilot.approach(0.0, -0.5, 2, A.Clearance(left=0.8, center=2.0, right=2.0, scale=1.0)) == (0.15, 0.0, True)


def test_frontier_direction_and_bias():
    """146：往看得到最多 unknown 的方向偏；那一側不夠空就不偏。"""
    import math

    from drive.autopilot import AutoPilot, Clearance, PilotConfig
    from drive.frontier import best_direction

    grid = np.zeros((100, 100), np.int8)       # 5 × 5 m 全部已知空地
    assert best_direction(grid, (0.0, 0.0), 0.05, (2.5, 2.5), 0.0) is None
    grid[70:, 30:70] = -1                       # +y 方向（車頭朝 +x 時是左邊）有一塊沒看過
    d = best_direction(grid, (0.0, 0.0), 0.05, (2.5, 2.5), 0.0)
    assert d is not None and abs(d - math.pi / 2) < math.radians(31)
    grid[60, :] = 100                           # 中間有牆擋住：看不到就不去
    assert best_direction(grid, (0.0, 0.0), 0.05, (2.5, 2.5), 0.0) is None

    pilot = AutoPilot(lambda bgr: (1, np.array([0.0, 1.0, 0.0])), None, G, PilotConfig(approach_m=0.6))
    pilot.goal_heading = math.pi / 2
    free = Clearance(left=2.0, center=2.0, right=2.0, scale=1.0)
    assert pilot.approach(0.15, 0.0, 1, free) == (0.15, 0.3, False)
    assert pilot.approach(0.15, 0.0, 1, Clearance(left=0.5, center=2.0, right=2.0, scale=1.0)) == (0.15, 0.0, False)


def test_frontier_prefers_unseen_sides_over_far_ahead():
    """146：正前方 1.5 m 以外沒看到、左側整片沒看過時，要往左而不是永遠直走。"""
    import math

    from drive.frontier import best_direction

    grid = np.full((100, 100), -1, np.int8)
    grid[35:65, 40:80] = 0                      # 車子周圍和前方 1.5 m 看過了
    grid[65:, :] = -1                           # 左邊沒看過
    grid[:35, :] = 100                          # 右邊是牆
    d = best_direction(grid, (0.0, 0.0), 0.05, (2.5, 2.5), 0.0)
    assert d is not None and d > math.radians(40)


def test_run_gate_without_time_limit():
    from drive.autopilot import RunGate
    g = RunGate(enable_timeout=0.5, max_run_s=0.0, stale_s=0.5)
    for t in (0.0, 100.0, 1000.0):
        g.on_enable(True, t)
        g.on_frame(t)
        assert g.update(t) == ("running", False) and g.remaining(t) is None
    g.done = True               # 繞完一圈
    assert g.update(1000.1) == ("done", True)
