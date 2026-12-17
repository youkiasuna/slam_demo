"""地圖鎖住之後的即時更新（160）。"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mapping.occupancy import FREE, OCCUPIED, OccupancyMapper  # noqa: E402


def test_locked_cells_follow_repeated_evidence_both_ways():
    m = OccupancyMapper()
    m.logodds[10, 10] = m.logodds[10, 11] = 2.0     # 原本的障礙
    m.logodds[20, 20] = m.logodds[20, 21] = -2.0    # 原本的空地
    m.lock_known()
    seen = np.zeros_like(m.logodds)
    seen[10, 10], seen[10, 11] = -3.0, -0.8         # 移走了 / 只看穿兩次
    seen[20, 20], seen[20, 21] = 3.0, 0.85          # 新東西 / 只看到一次
    assert m.apply_seen(seen, 2.5, -2.4) == (1, 1)
    m.restore_locked()
    g = m.grid()
    assert (g[10, 10], g[10, 11], g[20, 20], g[20, 21]) == (FREE, OCCUPIED, OCCUPIED, FREE)
    seen[20, 20] = -3.0                              # 新東西又拿走
    assert m.apply_seen(seen, 2.5, -2.4) == (0, 1)
