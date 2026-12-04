#!/usr/bin/env bash
# 閉環導航：單目 vs 雙目 OpenVINS（更新紀錄 057）。每個種子依序跑單目、雙目（一次只跑一個模擬，交錯讓兩邊遇到相近的主機負載），
# 設定同 b59（055）：房間內部目標（tools/interior_goals.py）、LOOP_PG=1 SCAN_MATCH=2、導航第 20 s 強制失效一次。
# 用法（pixi 環境內）：pixi run bash scripts/run_stereo_nav.sh
# 環境變數：SEEDS MODES（mono / stereo / mono_wheel / stereo_wheel，058 加編碼器）STEREO_BASELINE（m，預設 0.065）LABEL；
# 其餘傳給 run_nav_sim.sh
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
SEEDS="${SEEDS:-3 11 21 33 42 57 77}"
MODES="${MODES:-mono stereo}"
BASELINE="${STEREO_BASELINE:-0.065}"
LABEL="${LABEL:-stereo057}"
OUT="$ROOT/outputs/nav_bench/${LABEL}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"
echo "結果目錄：$OUT"

for seed in $SEEDS; do
  # 目標只依場景的障礙物配置決定，和單目 / 雙目無關（相同種子產生的目標和 b59 相同）
  python sim/generate_world.py --seed "$seed" --output "$OUT/worlds/seed_$seed" --no-depth > /dev/null
  python tools/interior_goals.py --manifest "$OUT/worlds/seed_$seed.json" --out "$OUT/goals_s$seed.json" > /dev/null
  for mode in $MODES; do
    b=0; [[ "$mode" == stereo* ]] && b="$BASELINE"
    w=0; [[ "$mode" == *wheel ]] && w=1
    mkdir -p "$OUT/$mode"
    echo "=== s$seed $mode：$(date +%T)"
    bash scripts/clean_sim_leftovers.sh > /dev/null 2>&1
    # SEED 一定要傳：沒傳時 run_nav_sim.sh 用 seed 42 的場景，057–084 每一輪都是這樣（更新紀錄 085）
    SEED="$seed" RUN_NAME="${LABEL}_${mode}_s$seed" STEREO_BASELINE="$b" WHEEL="$w" GOALS="$OUT/goals_s$seed.json" \
      ALLOW_UNKNOWN=1 LOOP=1 RELOC=1 EXCITE=1 LOOP_PG=1 SCAN_MATCH=2 TEST_FAULT_S="${TEST_FAULT_S:-20}" \
      timeout -k 60 3600 bash scripts/run_nav_sim.sh > "$OUT/$mode/s$seed.log" 2>&1
    grep -m1 "輸出目錄" "$OUT/$mode/s$seed.log" | sed 's/輸出目錄：//' >> "$OUT/$mode/runs.txt"
  done
done

python tools/summarize_nav_bench.py $(for m in $MODES; do echo "$OUT/$m"; done) | tee "$OUT/summary.md"
