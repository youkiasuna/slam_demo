#!/usr/bin/env bash
# 蒸餾資料：從錄影匯出影格（10 Hz），用 DA3 Metric Large（process_res 504）產生老師深度。
# seed 42 的錄影留作測試，不放進訓練。在 default 環境匯出、depth 環境推論：
#   pixi run bash depth/distill/prepare.sh [錄影名稱 ...]   # 不給名稱時用下面的預設兩份
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="$ROOT/outputs/distill"
PIXI="$(command -v pixi || echo "$HOME/.pixi/bin/pixi")"
RUNS=(
  seed7_chassis_imu200_smooth_20261023_172412
  seed123_chassis_imu200_smooth_20261023_172913
)
if [[ $# -gt 0 ]]; then RUNS=("$@"); fi
for run in "${RUNS[@]}"; do
  src="$ROOT/outputs/runs/$run"
  if [[ ! -d "$OUT/frames/$run" ]]; then
    nice -n 10 python "$ROOT/tools/export_frames.py" --bag "$src/bag" --out "$OUT/frames/$run" --every-sec 0.1
  fi
  if [[ ! -f "$OUT/teacher/$run/.done" ]]; then
    "$PIXI" run --manifest-path "$ROOT/pixi.toml" -e depth python "$ROOT/depth/predict_depth_da3.py" \
      --frames "$OUT/frames/$run" --manifest "$src/world.json" --out "$OUT/teacher/$run" --process-res 504
    touch "$OUT/teacher/$run/.done"
  fi
done
echo "完成：$(find "$OUT/frames" -name '*.png' | wc -l) 張影格"
