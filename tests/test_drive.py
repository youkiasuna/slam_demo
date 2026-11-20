"""drive/：行為模仿資料與單目深度安全層（更新紀錄 072）。"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drive.depth_safety import Clearance, Geometry, ScaleFilter, clearance, floor_scale, reactive_command, safe_command  # noqa: E402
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
