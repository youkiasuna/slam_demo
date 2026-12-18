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


def test_mv_fail_reasons_lists_all_failed_conditions():
    """更新紀錄 178：多視角錨點沒通過的條件全部列出；全通過回空；判斷和原本的 or 條件相同。"""
    from nav.relocalizer import mv_fail_reasons
    cfg = {"mv_min_inliers": 150, "mv_max_rms_px": 2.0}
    assert mv_fail_reasons(900, 1500, 1.8, False, False, cfg) == []
    r = mv_fail_reasons(113, 1613, 2.1, True, False, cfg)
    assert len(r) == 3 and "7%" in r[0] and "RMS" in r[1] and "障礙物" in r[2]
    assert mv_fail_reasons(130, 200, 1.0, False, True, cfg) == ["不確定度太大"]
    assert mv_fail_reasons(100, 100, 1.0, False, False, cfg)   # 100 < 0.8 × 150
