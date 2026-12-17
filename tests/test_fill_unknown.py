"""載入地圖後的補寫（148）：實車的 registered_verified 路徑在位姿沒確認時也要寫進 /map，但不進比對參考。"""
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nav.live_mapper import LiveMapper  # noqa: E402


def run(map_load: str, anchored_once: bool = True):
    node = SimpleNamespace(map_load=map_load, fill_unknown=True, anchored=True, anchored_once=anchored_once,
                           map_write="registered_verified", verified_t=-math.inf, verify_window_s=5.0, small_corr_t=-math.inf,
                           last_reg=(-math.inf, None), write_hold=0.0, last_write=None, write_min_move=0.0, write_min_turn=0.0,
                           intrinsics=None, mapper=MagicMock(), reg_mapper=MagicMock(), history=MagicMock(), record=[],
                           robot_radius=0.2, stats={"unverified": 0, "integrated": 0, "still": 0, "integrate_s": 0.0})
    node.filling = lambda: LiveMapper.filling(node)
    LiveMapper.write_registered(node, np.zeros((2, 2)), np.eye(4), np.eye(4), None, 100.0)
    return node


def test_loaded_map_writes_without_verification():
    n = run("m.npz")
    assert n.mapper.integrate.called and not n.reg_mapper.integrate.called
    assert n.mapper.mark_free_disk.call_args.kwargs["override_locked"] is False


def test_mapping_run_or_unanchored_still_gated():
    for n in (run(""), run("m.npz", anchored_once=False)):
        assert not n.mapper.integrate.called and n.stats["unverified"] == 1
