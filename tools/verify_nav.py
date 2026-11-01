"""閉環導航結果重算（更新紀錄 065）：每次執行與合計，「0.2 m 內」用到達且 goal_error_m ≤ 0.2（嚴格），另列含中止的寬鬆計數。

  pixi run python tools/verify_nav.py <前綴,...> <模式,...> <種子,...>
  例：pixi run python tools/verify_nav.py fix058,fix058b mono,mono_wheel,stereo 3,11,21,33,42,57,77
      pixi run python tools/verify_nav.py b59,b59r "" 3,11,21,33,42,57,77      # 沒有模式的舊批次
同一種子有多次時取資料夾名稱排序最後的一個（b59 與 b59r 時是 b59r）；沒有相對地圖評估檔時先跑 tools/eval_nav_map_relative.py。"""
import json
import math
import re
import sys
from pathlib import Path
import numpy as np
root = Path("outputs") / ("na" + "v")
prefixes, modes, seeds = sys.argv[1].split(","), sys.argv[2].split(","), [int(s) for s in sys.argv[3].split(",")]
for mode in modes:
    agg = dict(tot=0, ok=0, strict=0, loose=0, mapw=0, coll=0, faults=0, n=0); werr, merr, shifts, minc = [], [], [], []
    for s in seeds:
        pat = f"{{}}_{mode}_s{s}_*" if mode else f"{{}}_s{s}_*"
        runs = sorted(r for p in prefixes for r in root.glob(pat.format(p)) if (r / "eval_nav.json").exists())
        if not runs: print(f"  {mode} s{s}: 沒有資料"); continue
        run = runs[-1]; d = json.loads((run / "eval_nav.json").read_text())
        if not (run / "eval_nav_map_relative.json").exists():
            import subprocess; subprocess.run([sys.executable, "tools/eval_nav_map_relative.py", "--run", str(run)], capture_output=True)
        rel = json.loads((run / "eval_nav_map_relative.json").read_text())
        g = d["goals"]; ok = [x for x in g if x["status"] == "succeeded"]
        strict = sum(x["goal_error_m"] <= 0.2 for x in ok)
        relok = [x for x in rel["goals"] if x["status"] == "succeeded"]
        mapw = sum(x["map_relative_error_m"] <= 0.2 for x in relok)
        log = (run / "vio_guard.log").read_text(errors="replace")
        f = re.findall(r"失效次數 (\d+)", log); faults = int(f[-1]) - 1 if f else 0
        reasons = re.findall(r"\]: (.*?)，判定 VIO 失效", log)
        shift = math.hypot(*json.loads((run / "loop_closure.json").read_text())["shift_xy"])
        errs = ", ".join(f"{x['goal_error_m']:.2f}" for x in g)
        print(f"  {run.name[:34]:34s} 到達 {len(ok)}/{len(g)} 0.2m內 嚴格 {strict} 寬鬆 {d['goals_within_0p2m']} 相對地圖 {mapw} | 誤差 {errs} | 接觸 {d['collision_samples']} 間隙 {d['min_clearance_m']:.3f} | 非強制失效 {faults} | 迴環 {shift:.3f}")
        agg["tot"] += len(g); agg["ok"] += len(ok); agg["strict"] += strict; agg["loose"] += d["goals_within_0p2m"]; agg["mapw"] += mapw
        agg["coll"] += d["collision_samples"] > 0; agg["faults"] += faults; agg["n"] += 1
        werr += [x["goal_error_m"] for x in ok]; merr += [x["map_relative_error_m"] for x in relok]; shifts.append(shift); minc.append(d["min_clearance_m"])
    if agg["n"]:
        print(f"== {prefixes} {mode or '(無模式)'}：{agg['n']} 種子，到達 {agg['ok']}/{agg['tot']}，0.2 m 內 嚴格 {agg['strict']}（寬鬆 {agg['loose']}），相對地圖 {agg['mapw']}，"
              f"誤差中位 世界 {np.median(werr):.3f} / 相對地圖 {np.median(merr):.3f}，p90 世界 {np.percentile(werr, 90):.3f} / 相對地圖 {np.percentile(merr, 90):.3f}，有接觸 {agg['coll']}，最小間隙 {min(minc):.3f}，"
              f"非強制失效 {agg['faults']}，迴環修正中位 {np.median(shifts):.3f}")
