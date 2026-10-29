#!/usr/bin/env bash
# 更新紀錄 056：單目 vs 雙目 OpenVINS（同一份錄影，左相機 = 單目）。
# 錄雙目（基線 STEREO_BASELINE，相機 CAMERA_RATE Hz），每份錄影跑四組：
#   mono / stereo              加速度計不補償
#   mono_acc / stereo_acc      Ta = diag(1.07, 1, 1)：record_sim.sh 不降 /clock，模擬 IMU 前進軸約高 7%（更新紀錄 026）
# 單目用目前的設定；雙目關掉線上外參校正（calib_cam_extrinsics=false）：開著時右相機外參會漂、等於基線變成
# 自由變數，seed 3 試跑 ATE 0.387 m、尺度 0.896，關掉是 0.032 m、1.002（更新紀錄 056）。實機的雙目外參用 Kalibr 標定後固定。
# 行駛方式兩種：strong（0.05–0.32 m/s、週期 3 s，原本錄影的強激勵）與 weak（0.08–0.10 m/s，
# 接近導航中等速慢行、單目尺度不可觀的情況，更新紀錄 021）。
# 已完成的錄影與評估會跳過，可以中斷後重跑。在 default 環境執行：pixi run bash scripts/run_stereo_compare.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNS="$ROOT/outputs/runs"
REPORT_DIR="$ROOT/outputs/reports"
mkdir -p "$RUNS" "$REPORT_DIR"

SEEDS="${SEEDS:-3 33 57}"
PROFILES="${PROFILES:-strong weak}"
export STEREO_BASELINE="${STEREO_BASELINE:-0.065}"
export CAMERA_RATE="${CAMERA_RATE:-15}"
ACC_COMP="${ACC_COMP:-1.07 1 1}"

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

for seed in $SEEDS; do
  for profile in $PROFILES; do
    name="stereo056_seed${seed}_${profile}"
    if [[ -n "$(latest_completed "$name")" ]]; then
      echo "略過錄影（已完成）：$name"
      continue
    fi
    echo "=== 錄影：$name"
    RUN_NAME="$name" SEED="$seed" STYLE=smooth SPEED="$(speed_of "$profile")" \
      bash "$ROOT/scripts/record_sim.sh" || echo "錄影失敗：$name（繼續下一個）"
  done
done

# 同一份錄影的單目與雙目同時跑（各自的 ROS domain），兩組 OpenVINS 共約 2 核，不互搶
for seed in $SEEDS; do
  for profile in $PROFILES; do
    name="stereo056_seed${seed}_${profile}"
    run="$(latest_completed "$name")"
    [[ -n "$run" ]] || { echo "沒有可用錄影：$name"; continue; }
    for acc in "" "_acc"; do
      pids=()
      for cams in mono stereo; do
        label="${cams}${acc}"
        [[ -f "$run/slam/$label/eval_$label.json" ]] && continue
        echo "=== OpenVINS：$name $label"
        domain=$([[ $cams == mono ]] && echo 65 || echo 66)
        SLAM_DOMAIN_ID="$domain" OV_STEREO=$([[ $cams == mono ]] && echo 0 || echo 1) \
          OV_SET="$([[ $cams == stereo ]] && echo calib_cam_extrinsics=false)" \
          OV_ACCEL_SCALE="$([[ -n $acc ]] && echo "$ACC_COMP")" \
          bash "$ROOT/scripts/run_openvins.sh" "$run" "$label" > "$run/run_$label.log" 2>&1 &
        pids+=("$!")
      done
      for pid in "${pids[@]}"; do wait "$pid" || echo "有一組 OpenVINS 失敗：$name（見 $run/run_*.log）"; done
    done
  done
done

stamp=$(date +%Y%m%d_%H%M%S)
python "$ROOT/tools/summarize_slam.py" --filter stereo056 --csv "$REPORT_DIR/stereo_compare_$stamp.csv" \
  | tee "$REPORT_DIR/stereo_compare_$stamp.md"
