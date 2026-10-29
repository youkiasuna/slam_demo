#!/usr/bin/env bash
# 編譯 Gazebo 畫面外掛（sim/gui_plugins/，目前只有互動模式的「目標箭頭」GoalArrow，更新紀錄 053）到 build/gui_plugins/。
# 用法（pixi 環境內）：bash scripts/build_gui_plugins.sh；view_sim.sh 在互動模式找不到 libGoalArrow.so 時會自動呼叫。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/build/gui_plugins"
mkdir -p "$ROOT/build"
cmake -S "$ROOT/sim/gui_plugins/goal_arrow" -B "$OUT" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="${CONDA_PREFIX:-}" > "$OUT.cmake.log" 2>&1 || { mkdir -p "$OUT"; cat "$OUT.cmake.log" >&2; exit 1; }
cmake --build "$OUT" -j 4
echo "$OUT/libGoalArrow.so"
