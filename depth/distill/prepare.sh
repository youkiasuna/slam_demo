#!/usr/bin/env bash
# 蒸餾資料：從錄影匯出影格（10 Hz），用 DA3 Metric Large（process_res 504）產生老師深度。
# seed 42 的錄影留作測試，不放進訓練。在 default 環境匯出、depth 環境推論：
#   pixi run bash depth/distill/prepare.sh [錄影名稱 ...]   # 不給名稱時用下面的預設兩份
#   pixi run bash depth/distill/prepare.sh outputs/real/<run> ...   # 實車錄影：給資料夾路徑，內參用 car/car.json（更新紀錄 069）
# 標註完 train.py train 會把老師資料夾裡所有標好的錄影（模擬 + 實車）一起訓練。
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
  if [[ -d "$run" ]]; then src="$(cd "$run" && pwd)"; run="$(basename "$src")"; else src="$ROOT/outputs/runs/$run"; fi
  manifest="$src/world.json"; [[ -f "$manifest" ]] || manifest="$src/car/car.json"   # 實車沒有 world.json
  [[ -f "$manifest" && -d "$src/bag" ]] || { echo "找不到 $src/bag 或內參（world.json / car/car.json）" >&2; exit 1; }
  EXTRA=(); [[ "$manifest" == */car/car.json ]] && EXTRA=(--drive-only)   # 實車：只取開車那段（靜止等待的畫面幾乎一樣，070）
  if [[ ! -d "$OUT/frames/$run" ]]; then
    nice -n 10 python "$ROOT/tools/export_frames.py" --bag "$src/bag" --out "$OUT/frames/$run" --every-sec 0.1 "${EXTRA[@]}"
  fi
  if [[ ! -f "$OUT/teacher/$run/.done" ]]; then
    "$PIXI" run --manifest-path "$ROOT/pixi.toml" -e depth python "$ROOT/depth/predict_depth_da3.py" \
      --frames "$OUT/frames/$run" --manifest "$manifest" --out "$OUT/teacher/$run" --process-res 504
    touch "$OUT/teacher/$run/.done"
  fi
done
echo "完成：$(find "$OUT/frames" -name '*.png' | wc -l) 張影格"
