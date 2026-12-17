"""沿左牆走（164）。"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drive.wall_follow import WallFollower, map_distances  # noqa: E402


def test_map_distances_in_car_frame():
    g = np.zeros((100, 100), np.int8)
    g[60, :] = 100          # y = 3.025 的牆
    left, front = map_distances(g, (0, 0), 0.05, (2.5, 2.5), 0.0)
    assert abs(left - 0.525) < 0.03 and front is None
    left, front = map_distances(g, (0, 0), 0.05, (2.5, 2.5), math.pi / 2)   # 面向牆
    assert left is None and abs(front - 0.525) < 0.03


def test_keeps_wall_on_left():
    f = WallFollower()
    assert f.command(2.0, 2.0, None, None) == (f.cfg.v, 0.0)          # 還沒碰過牆：直走
    v, w = f.command(0.4, 2.0, None, None)
    assert v == 0 and w < 0                                            # 前方擋住：原地右轉
    assert f.command(0.6, 2.0, 0.35, None)[0] == 0                     # 遲滯：還沒空出夠多
    assert f.command(1.0, 2.0, 0.25, None)[1] < 0                      # 太近：往右偏
    assert f.command(1.0, 2.0, 0.55, None)[1] > 0                      # 太遠：往左偏
    assert f.command(1.0, 2.0, None, None)[1] > 0                      # 牆沒了：往左繞
    assert f.command(1.0, 0.3, None, None)[1] == 0                     # 左前方有東西：不往左
