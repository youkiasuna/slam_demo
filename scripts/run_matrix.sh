#!/usr/bin/env bash
# 階段 2 測試矩陣：依序錄影（需要 GPU），再依序跑 OpenVINS 與 ORB-SLAM3（避免互搶 CPU 影響速度量測）。
# 已完成的錄影與評估會跳過，可以中斷後重跑。在 default 環境執行：pixi run matrix
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNS="$ROOT/outputs/runs"
REPORT_DIR="$ROOT/outputs/reports"
mkdir -p "$RUNS" "$REPORT_DIR"

# 名稱 seed IMU位置 IMU頻率 紋理 行駛方式 重複次數（SLAM 在同一份錄影上重跑幾次，看結果的變異）
MATRIX=(
  "seed42_chassis_imu200_smooth_strong 42 chassis 200 1 smooth 3"
  "seed7_chassis_imu200_smooth 7 chassis 200 1 smooth 1"
  "seed123_chassis_imu200_smooth 123 chassis 200 1 smooth 1"
  "seed42_phone_imu200_smooth 42 phone 200 1 smooth 1"
  "seed42_phone_imu60_smooth 42 phone 60 1 smooth 1"
  "seed42_chassis_imu200_smooth_plain 42 chassis 200 0 smooth 1"
  "seed42_chassis_imu200_stopturn 42 chassis 200 1 stop_turn 1"
)
SPEED="0.05 0.32 3.0"

latest_completed() {  # 回傳某名稱最新一次駕駛完成的錄影目錄
  local name="$1" dir
  for dir in $(ls -d "$RUNS/${name}_2"* 2>/dev/null | sort -r); do
    if grep -q '"result": "completed"' "$dir/drive_summary.json" 2>/dev/null; then
      echo "$dir"
      return
    fi
  done
}

for entry in "${MATRIX[@]}"; do
  read -r name seed mount rate texture style _ <<<"$entry"
  if [[ -n "$(latest_completed "$name")" ]]; then
    echo "略過錄影（已完成）：$name"
    continue
  fi
  echo "=== 錄影：$name"
  RUN_NAME="$name" SEED="$seed" IMU_MOUNT="$mount" IMU_RATE="$rate" TEXTURE="$texture" \
    STYLE="$style" SPEED="$SPEED" bash "$ROOT/scripts/record_sim.sh" || echo "錄影失敗：$name（繼續下一個）"
done

# OpenVINS（ROS，即時播放）與 ORB-SLAM3（離線）可同時跑：前者用獨立的 ROS domain，後者不用 ROS
for entry in "${MATRIX[@]}"; do
  read -r name _ _ _ _ _ repeats <<<"$entry"
  run="$(latest_completed "$name")"
  [[ -n "$run" ]] || { echo "沒有可用錄影：$name"; continue; }
  for k in $(seq 1 "$repeats"); do
    suffix=$([[ $k == 1 ]] || echo "_r$k")
    ov="openvins$suffix"; orb="orbslam3$suffix"
    pids=()
    if [[ ! -f "$run/slam/$ov/eval_$ov.json" ]]; then
      echo "=== OpenVINS：$name $ov"
      SLAM_DOMAIN_ID=65 bash "$ROOT/scripts/run_openvins.sh" "$run" "$ov" > "$run/run_$ov.log" 2>&1 &
      pids+=("$!")
    fi
    if [[ ! -f "$run/slam/$orb/eval_${orb}_rt.json" ]]; then
      echo "=== ORB-SLAM3：$name $orb"
      bash "$ROOT/scripts/run_orbslam3.sh" "$run" "$orb" > "$run/run_$orb.log" 2>&1 &
      pids+=("$!")
    fi
    for pid in "${pids[@]}"; do wait "$pid" || echo "有一組 SLAM 失敗：$name（見 $run/run_*.log）"; done
  done
done

stamp=$(date +%Y%m%d_%H%M%S)
python "$ROOT/tools/summarize_slam.py" --csv "$REPORT_DIR/slam_compare_$stamp.csv" | tee "$REPORT_DIR/slam_compare_$stamp.md"
