#!/usr/bin/env bash
# 階段 5 故障注入矩陣：對三個場景的錄影注入時間偏移、抖動、掉幀、延遲，離線跑 OpenVINS 並彙整。
# 在 default 環境執行：pixi run bash scripts/run_fault_matrix.sh
# 已完成的組合會跳過，可以中斷後重跑。評估完刪掉注入後的 bag（每份約 140 MB），只留結果。
# OpenVINS 佔 CPU，不要和閉環模擬同時跑（會影響兩邊的量測）。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/outputs/fault"
mkdir -p "$OUT"

SOURCES=(
  "seed42 $ROOT/outputs/runs/seed42_step25_20261024_011740"
  "seed7 $ROOT/outputs/runs/seed7_chassis_imu200_smooth_20261023_172412"
  "seed123 $ROOT/outputs/runs/seed123_chassis_imu200_smooth_20261023_172913"
)
# 名稱 IMU偏移ms IMU抖動ms 掉幀比例 影像延遲ms OpenVINS覆蓋設定（- 表示無）
CONFIGS=(
  "base 0 0 0 0 -"
  "off5 5 0 0 0 -"
  "off10 10 0 0 0 -"
  "off20 20 0 0 0 -"
  "off50 50 0 0 0 -"
  "off20_nocalib 20 0 0 0 calib_cam_timeoffset=false"
  "jit2 0 2 0 0 -"
  "jit5 0 5 0 0 -"
  "jit10 0 10 0 0 -"
  "drop5 0 0 0.05 0 -"
  "drop20 0 0 0.20 0 -"
  "delay50 0 0 0 50 -"
  "delay100 0 0 0 100 -"
  "delay200 0 0 0 200 -"
)

for src in "${SOURCES[@]}"; do
  read -r sname srun <<<"$src"
  for cfg in "${CONFIGS[@]}"; do
    read -r cname off jit drop delay ovset <<<"$cfg"
    run="$OUT/${sname}_${cname}"
    if [[ -f "$run/slam/openvins/eval_openvins.json" ]]; then
      echo "略過（已完成）：${sname}_${cname}"
      continue
    fi
    echo "=== $(date +%T) ${sname}_${cname}"
    python "$ROOT/tools/fault_injector.py" --run "$srun" --out "$run" --imu-offset-ms "$off" \
      --imu-jitter-ms "$jit" --drop-frac "$drop" --image-delay-ms "$delay" > /dev/null
    [[ "$ovset" == "-" ]] && ovset=""
    OV_SET="$ovset" SLAM_DOMAIN_ID=67 bash "$ROOT/scripts/run_openvins.sh" "$run" openvins > "$run/run_openvins.log" 2>&1 \
      || echo "OpenVINS 失敗：${sname}_${cname}（見 $run/run_openvins.log）"
    rm -rf "$run/bag" "$run/slam/openvins/slam_bag"
  done
done

stamp=$(date +%Y%m%d_%H%M%S)
mkdir -p "$ROOT/outputs/reports"
python "$ROOT/tools/summarize_slam.py" --runs "$OUT" --csv "$ROOT/outputs/reports/fault_$stamp.csv" \
  | tee "$ROOT/outputs/reports/fault_$stamp.md"
