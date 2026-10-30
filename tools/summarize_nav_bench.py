"""彙整一組或多組導航基準測試（outputs/nav_bench/<組>），包含相對地圖的終點誤差。

用法：python tools/summarize_nav_bench.py outputs/nav_bench/A outputs/nav_bench/B ...
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def vio_faults(run: Path) -> int | None:
    """vio_guard 結束時印的「失效次數 N」（含測試用強制失效），沒有就 None。"""
    log = run / "vio_guard.log"
    found = re.findall(r"失效次數 (\d+)", log.read_text(errors="replace")) if log.exists() else []
    return int(found[-1]) if found else None


def summarize(bench: Path) -> dict:
    runs = [Path(p) for p in (bench / "runs.txt").read_text().split()]
    goals_total = succeeded = within_map = within_world = collided = 0
    map_errs, world_errs, clearances, ates, faults = [], [], [], [], []
    for run in runs:
        if (n := vio_faults(run)) is not None:
            faults.append(n)
        nav_file, log_file = run / "eval_nav.json", run / "goals_log.json"
        if not nav_file.exists() or not log_file.exists():
            goals_total += 5
            continue
        nav = json.loads(nav_file.read_text())
        subprocess.run([sys.executable, str(ROOT / "tools" / "eval_nav_map_relative.py"), "--run", str(run)],
                       capture_output=True, check=False)
        rel = json.loads((run / "eval_nav_map_relative.json").read_text())
        goals_total += nav["goals_total"]
        succeeded += nav["goals_succeeded"]
        collided += nav["collision_samples"] > 0
        clearances.append(nav["min_clearance_m"])
        slam_file = run / "eval_slam_live.json"
        if slam_file.exists():
            ates.append(json.loads(slam_file.read_text())["ate_se3_m"])
        for g in rel["goals"]:
            if g["status"] == "succeeded":
                map_errs.append(g["map_relative_error_m"])
                world_errs.append(g["world_error_m"])
                within_map += g["map_relative_error_m"] <= 0.2
                within_world += g["world_error_m"] <= 0.2
    med = lambda v: round(float(np.median(v)), 3) if v else None
    return {"bench": bench.name, "runs": len(runs), "goals": goals_total,
            "reached_rate": round(succeeded / max(1, goals_total), 3),
            "within_0p2m_map_rate": round(within_map / max(1, goals_total), 3),
            "within_0p2m_world_rate": round(within_world / max(1, goals_total), 3),
            "map_rel_err_median_m": med(map_errs), "world_err_median_m": med(world_errs),
            "runs_with_collision": collided, "min_clearance_m": round(min(clearances), 3) if clearances else None,
            "vio_ate_median_m": med(ates), "vio_faults_total": sum(faults) if faults else None}


def main() -> int:
    rows = [summarize(Path(p)) for p in sys.argv[1:]]
    cols = ["bench", "runs", "reached_rate", "within_0p2m_map_rate", "within_0p2m_world_rate", "map_rel_err_median_m",
            "world_err_median_m", "runs_with_collision", "min_clearance_m", "vio_ate_median_m", "vio_faults_total"]
    print("| " + " | ".join(cols) + " |")
    print("| " + " | ".join("---" for _ in cols) + " |")
    for r in rows:
        print("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
