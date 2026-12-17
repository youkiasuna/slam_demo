"""沿左牆走（164）。"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drive.wall_follow import LapDetector, WallFollower, map_distances  # noqa: E402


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


def _drive(lap, pts, on_wall=True):
    """沿折線每 0.1 m 餵一次，回傳第一次的結果和位置。"""
    for a, b in zip(pts, pts[1:]):
        n = max(int(math.dist(a, b) / 0.1), 1)
        for i in range(n):
            xy = (a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n)
            r = lap.update(xy, on_wall)
            if r:
                return r, xy
    return None, None


def test_lap_back_to_start():
    r, xy = _drive(LapDetector(), [(0, 0), (3, 0), (3, 2), (0, 2), (0, 0)], on_wall=False)
    assert r == "start" and math.hypot(*xy) <= 0.5


def test_lap_back_to_wall_contact_when_start_is_in_the_middle():
    lap = LapDetector()
    assert _drive(lap, [(0, 0), (2, 0)], on_wall=False) == (None, None)
    r, xy = _drive(lap, [(2, 0), (2, 2), (-2, 2), (-2, -2), (2, -2), (2, 0)])
    assert r == "contact" and math.dist(xy, (2, 0)) <= 0.5


def test_manual_move_is_not_distance():
    lap = LapDetector()
    lap.update((0, 0), False)
    lap.update((10, 0), False)
    assert lap.travelled == 0


def _room():
    g = np.full((80, 80), -1, np.int8)      # 4 x 4 m，原點在 (-2, -2)
    g[20:60, 20:60] = 0
    return g


def test_left_view_and_look_left():
    from drive.explore_plan import Explorer, left_view
    g = _room()
    assert left_view(g, (-2, -2), 0.05, (0.0, 0.7), 0.0, 0.9) == "unknown"      # 左邊（+y）出了看過的範圍
    assert left_view(g, (-2, -2), 0.05, (0.0, -0.7), 0.0, 0.9) == "open"
    g[50:52, 20:60] = 100
    assert left_view(g, (-2, -2), 0.05, (0.0, 0.0), 0.0, 0.9) == "wall"
    e = Explorer()
    e.observe(_room(), (-2, -2), 0.05, (0.0, 0.7), 0.0, 0.0)
    v, w = e.command(2.0, 2.0, None, None)
    assert v == 0 and w > 0                                                     # 原地左轉去看
    e.observe(_room(), (-2, -2), 0.05, (0.0, 0.7), math.pi / 2, 3.0)
    assert e.command(2.0, 2.0, None, None)[0] > 0                               # 轉完往前


def test_plan_to_unknown_then_home_and_finish():
    from drive.explore_plan import Explorer, plan_path
    g = np.full((80, 80), 100, np.int8)
    g[20:60, 20:60] = 0
    g[30:50, 60:70] = -1                                                        # 右邊一塊沒看過
    path, target = plan_path(g, (-2, -2), 0.05, (-0.5, 0.0), clear_m=0.3)
    assert target[0] > 0.5 and math.dist(path[0], (-0.5, 0.0)) < 0.06
    assert plan_path(g, (-2, -2), 0.05, (-0.5, 0.0), skip=[(1.0, y / 10) for y in range(-6, 7, 3)], clear_m=0.3) is None
    g[g == -1] = 100                                                            # 全部看過了
    e = Explorer()
    e.observe(g, (-2, -2), 0.05, (0.0, 0.0), 0.0, 0.0)
    e.travelled = 5.0
    assert e._go_explore() and e.mode == "home"
    e.command(2.0, 2.0, None, None)
    assert e.finished and e.command(2.0, 2.0, None, None) == (0.0, 0.0)


def test_narrow_passage_is_not_entered():
    from drive.explore_plan import Explorer, passage_width
    g = np.zeros((80, 80), np.int8)
    g[34, 40:80] = 100          # y = -0.275
    g[46, 40:80] = 100          # y = 0.325：往 +x 是 0.6 m 寬的窄縫
    assert passage_width(g, (-2, -2), 0.05, (0.0, 0.0), 0.0) < 0.7
    assert passage_width(g, (-2, -2), 0.05, (0.0, 0.0), math.pi) > 0.7
    e = Explorer()
    e.observe(g, (-2, -2), 0.05, (0.0, 0.0), 0.0, 0.0)
    v, w = e.command(2.0, 2.0, 0.3, None)
    assert v == 0 and w < 0 and e.state == "前面太窄，右轉"
