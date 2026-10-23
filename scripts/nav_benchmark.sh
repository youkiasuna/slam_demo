#!/usr/bin/env bash
# 導航基準測試：同一個設定連續跑 N 次閉環（一次只跑一個，避免搶 CPU），最後彙整。
# 用法（pixi 環境內）：REPEATS=3 LABEL=reloc RELOC=1 bash scripts/nav_benchmark.sh
# 其餘環境變數會傳給 run_nav_sim.sh（SEED、GOALS、DEPTH_TOPIC、RELOC…）。
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPEATS="${REPEATS:-3}"
LABEL="${LABEL:-default}"
OUT="$ROOT/outputs/nav_bench/${LABEL}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"
echo "結果目錄：$OUT"

for k in $(seq 1 "$REPEATS"); do
  echo "=== 第 $k / $REPEATS 次：$(date +%T)"
  RUN_NAME="${LABEL}_r$k" bash "$ROOT/scripts/run_nav_sim.sh" > "$OUT/run_$k.log" 2>&1
  run_dir=$(grep -m1 "輸出目錄" "$OUT/run_$k.log" | sed 's/輸出目錄：//')
  echo "$run_dir" >> "$OUT/runs.txt"
done

python - "$OUT" <<'EOF'
import json, sys, statistics as st
from pathlib import Path
out = Path(sys.argv[1])
rows = []
for run in (out / "runs.txt").read_text().split():
    run = Path(run)
    try:
        nav = json.loads((run / "eval_nav.json").read_text())
        slam = json.loads((run / "eval_slam_live.json").read_text())
    except FileNotFoundError:
        rows.append({"run": run.name, "error": "缺少評估檔"})
        continue
    errs = [g["goal_error_m"] for g in nav["goals"] if g["status"] == "succeeded"]
    rows.append({"run": run.name, "succeeded": nav["goals_succeeded"], "total": nav["goals_total"],
                 "within_0p3m": sum(g["goal_error_m"] <= 0.3 for g in nav["goals"]),
                 "collisions": nav["collision_samples"], "min_clearance_m": round(nav["min_clearance_m"], 3),
                 "goal_err_median_m": round(st.median(errs), 3) if errs else None,
                 "vio_ate_m": round(slam["ate_se3_m"], 3)})
ok = [r for r in rows if "error" not in r]
summary = {"runs": rows,
           "success_rate": sum(r["succeeded"] for r in ok) / max(1, sum(r["total"] for r in ok)),
           "within_0p3m_rate": sum(r["within_0p3m"] for r in ok) / max(1, sum(r["total"] for r in ok)),
           "runs_with_collision": sum(r["collisions"] > 0 for r in ok),
           "min_clearance_m": min((r["min_clearance_m"] for r in ok), default=None)}
(out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
print(json.dumps(summary, indent=2, ensure_ascii=False))
EOF
