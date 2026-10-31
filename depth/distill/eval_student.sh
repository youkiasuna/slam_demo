#!/usr/bin/env bash
# 在 seed 42 測試錄影（不在訓練資料內）評估一個深度模型：預測 → VIO 特徵點尺度校正（1 秒視窗）→ 與 Gazebo 真值深度比較。
#   pixi run bash depth/distill/eval_student.sh <best.pt> <名稱>
# 結果：outputs/runs/<測試錄影>/eval_depth_<名稱>{,_raw}.json
# FRAMES=frames_depth_phone：改用手機式劣化的影格（depth/distill/phone_aug.py 產生，更新紀錄 061）；名稱要自己加區別
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PIXI="$(command -v pixi || echo "$HOME/.pixi/bin/pixi")"
CKPT="$1"
NAME="$2"
TEST="$ROOT/outputs/runs/${TEST_RUN:-seed42_depth_smooth_20261023_185230}"
PRED="$TEST/depth_$NAME"
"$PIXI" run --manifest-path "$ROOT/pixi.toml" -e depth python "$ROOT/depth/distill/train.py" predict \
  --ckpt "$CKPT" --frames "$TEST/${FRAMES:-frames_depth}" --out "$PRED"
python "$ROOT/tools/eval_depth.py" --bag "$TEST/bag" --pred-dir "$PRED" --out "$TEST/eval_depth_${NAME}_raw.json" > /dev/null
python "$ROOT/tools/rescale_depth.py" --slam-bag "$TEST/slam/openvins/slam_bag" --manifest "$TEST/world.json" \
  --pred-dir "$PRED" --out "${PRED}_rescaled" --window-s 1 > /dev/null
python "$ROOT/tools/eval_depth.py" --bag "$TEST/bag" --pred-dir "${PRED}_rescaled" --out "$TEST/eval_depth_${NAME}.json" > /dev/null
python - "$TEST" "$NAME" <<'PY'
import json, sys
from pathlib import Path
test, name = Path(sys.argv[1]), sys.argv[2]
for tag in (f"{name}_raw", name):
    a = json.loads((test / f"eval_depth_{tag}.json").read_text())["all"]
    print(f"{tag:28s} AbsRel {a['abs_rel']:.3f}  δ1 {a['delta1']:.3f}  RMSE {a['rmse_m']:.2f} m  偏差 {a['bias_m']:+.2f} m")
PY
