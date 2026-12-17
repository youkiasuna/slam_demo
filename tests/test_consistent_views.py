"""開機定位只用彼此一致的視角（151）。"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nav.relocalizer import consistent_views  # noqa: E402


def view(x, yaw_deg, inliers):
    a = math.radians(yaw_deg)
    anchor = np.eye(4)
    anchor[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    anchor[0, 3] = x
    return (0.0, None, None, None, anchor, inliers, None)


def test_keeps_largest_agreeing_group():
    cam = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0.1], [0, 0, 0, 1]], float)   # 光軸朝 +x
    good = [view(1.0, 10, 100), view(1.1, 12, 100)]
    bad = [view(4.0, 10, 150), view(1.0, 100, 150)]
    assert consistent_views(good + bad, cam) == good
    assert consistent_views(bad[:1], cam) == bad[:1]
