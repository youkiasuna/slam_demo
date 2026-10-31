#!/usr/bin/env bash
# 更新紀錄 058：單目、單目 + 輪速編碼器、雙目 OpenVINS（離線、同一份錄影）。
# 錄雙目（056 的設定：65 mm、15 Hz）並錄後輪角度，每份錄影跑五組：
#   mono           目前的設定（左相機）
#   mono_wheel     + 霍爾編碼器（每圈 1320 脈衝 = 11 PPR × 減速 30 × 4 倍頻，測速視窗 0.1 s）
#   mono_wheel40   + 光遮斷碼盤（20 格、雙邊 = 每圈 40 脈衝，視窗 0.5 s，前進速度雜訊放大到 0.04 m/s）
#   stereo         雙目（外參固定，056）
#   stereo_wheel   雙目 + 霍爾編碼器
# 編碼器的輪徑都故意差 2%（沒校準），打滑與滑移轉向的側滑來自 Gazebo 物理。行駛方式同 056（strong / weak）。
# 已完成的錄影與評估會跳過，可以中斷後重跑。在 default 環境執行：pixi run bash scripts/run_wheel_compare.sh
# 標籤加 _phone（例：mono_phone、mono_wheel_phone）：影像先經過手機相機劣化（OV_DEGRADE=phone，更新紀錄 061）
# PREFIX 改錄影名稱前綴，搭配 record_sim.sh 的 TEXTURE / CAMERA_HFOV 跑特殊場景（例：PREFIX=special059_plain TEXTURE=0）
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNS="$ROOT/outputs/runs"
REPORT_DIR="$ROOT/outputs/reports"
mkdir -p "$RUNS" "$REPORT_DIR"

SEEDS="${SEEDS:-3 33 57}"
PROFILES="${PROFILES:-strong weak}"
LABELS="${LABELS:-mono mono_wheel mono_wheel40 stereo stereo_wheel}"
PREFIX="${PREFIX:-wheel058}"
export STEREO_BASELINE="${STEREO_BASELINE:-0.065}"
export CAMERA_RATE="${CAMERA_RATE:-15}"

speed_of() {
  case "$1" in
    strong) echo "0.05 0.32 3.0" ;;
    weak) echo "0.08 0.10 3.0" ;;
    *) echo "未知的行駛方式：$1" >&2; return 1 ;;
  esac
}

latest_completed() {  # 回傳某名稱最新一次駕駛完成、錄影完整的目錄
  local name="$1" dir
  for dir in $(ls -d "$RUNS/${name}_2"* 2>/dev/null | sort -r); do
    if grep -q '"result": "completed"' "$dir/drive_summary.json" 2>/dev/null; then
      echo "$dir"
      return
    fi
  done
}

run_label() {  # 參數：錄影目錄、標籤、ROS domain
  local run="$1" label="$2" stereo=0 wheel=0 set="" cpr=1320 window=0.1 degrade="" label_base=""
  [[ "$label" == *_phone ]] && { degrade=phone; label_base="${label%_phone}"; } || label_base="$label"
  [[ "$label" == stereo* ]] && { stereo=1; set="calib_cam_extrinsics=false"; }
  [[ "$label" == *wheel* ]] && wheel=1
  [[ "$label_base" == *wheel40 ]] && { cpr=40; window=0.5; set="$set wheel_sigma_forward=0.04"; }
  SLAM_DOMAIN_ID="$3" OV_STEREO="$stereo" OV_WHEEL="$wheel" OV_WHEEL_CPR="$cpr" OV_WHEEL_WINDOW="$window" OV_SET="$set" OV_DEGRADE="$degrade" \
    bash "$ROOT/scripts/run_openvins.sh" "$run" "$label" > "$run/run_$label.log" 2>&1
}

for seed in $SEEDS; do
  for profile in $PROFILES; do
    name="${PREFIX}_seed${seed}_${profile}"
    if [[ -n "$(latest_completed "$name")" ]]; then
      echo "略過錄影（已完成）：$name"
      continue
    fi
    echo "=== 錄影：$name"
    RUN_NAME="$name" SEED="$seed" STYLE=smooth SPEED="$(speed_of "$profile")" \
      bash "$ROOT/scripts/record_sim.sh" || echo "錄影失敗：$name（繼續下一個）"
  done
done

# 一次兩組 OpenVINS（各自的 ROS domain），共約 2 核，不互搶
for seed in $SEEDS; do
  for profile in $PROFILES; do
    name="${PREFIX}_seed${seed}_${profile}"
    run="$(latest_completed "$name")"
    [[ -n "$run" ]] || { echo "沒有可用錄影：$name"; continue; }
    todo=()
    for label in $LABELS; do
      [[ -f "$run/slam/$label/eval_$label.json" ]] || todo+=("$label")
    done
    for ((i = 0; i < ${#todo[@]}; i += 2)); do
      pids=()
      for j in 0 1; do
        label="${todo[i + j]:-}"
        [[ -n "$label" ]] || continue
        echo "=== OpenVINS：$name $label"
        run_label "$run" "$label" $((65 + j)) &
        pids+=("$!")
      done
      for pid in "${pids[@]}"; do wait "$pid" || echo "有一組 OpenVINS 失敗：$name（見 $run/run_*.log）"; done
    done
  done
done

stamp=$(date +%Y%m%d_%H%M%S)
python "$ROOT/tools/summarize_slam.py" --filter "$PREFIX" --csv "$REPORT_DIR/${PREFIX}_compare_$stamp.csv" \
  | tee "$REPORT_DIR/${PREFIX}_compare_$stamp.md"
