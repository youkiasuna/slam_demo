"""開機定位的自動原地轉（147）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hw"))
from teleop_web import Locator  # noqa: E402


def test_turns_then_pauses_and_times_out():
    loc = Locator()
    assert loc.turn(0.0) is None and not loc.on
    loc.start(10.0)
    assert loc.turn(10.5) == Locator.W          # 轉
    assert loc.turn(13.0) == 0.0                # 停著看
    assert loc.turn(10.0 + Locator.TURN_S + Locator.PAUSE_S + 0.1) == Locator.W
    assert loc.turn(10.0 + Locator.LIMIT_S) is None
    loc.stop()
    assert not loc.on


def test_allowed_during_boot_or_recovery_only():
    from types import SimpleNamespace

    from teleop_web import TeleopWeb

    def allowed(phase, guard):
        return TeleopWeb.locate_allowed(SimpleNamespace(dashboard=SimpleNamespace(phase=phase, guard=guard)))

    assert allowed("boot_localizing", "recovering") and allowed("navigating_loaded", "recovering")
    assert not allowed("navigating_loaded", "ok") and not allowed("mapping", "recovering")
