#!/usr/bin/env bash
# 產生場景 → 啟動 Gazebo → 橋接 → 錄影 → 資料收集駕駛 → 收尾。
# 在 pixi 環境內執行：pixi run record
# 可用環境變數調整：SEED IMU_MOUNT IMU_RATE TEXTURE LAPS RECORD_DEPTH RUN_NAME FORCE_GPU
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SEED="${SEED:-42}"
IMU_MOUNT="${IMU_MOUNT:-chassis}"
IMU_RATE="${IMU_RATE:-200}"
TEXTURE="${TEXTURE:-1}"
LAPS="${LAPS:-2}"
RECORD_DEPTH="${RECORD_DEPTH:-0}"
RUN_NAME="${RUN_NAME:-seed${SEED}_${IMU_MOUNT}_imu${IMU_RATE}$([[ $TEXTURE == 1 ]] || echo _plain)}"
RUN="$ROOT/outputs/runs/${RUN_NAME}_$(date +%Y%m%d_%H%M%S)"
MIN_FREE_GB=20

# --- 事前檢查 ---------------------------------------------------------------
free_gb=$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc '0-9')
if (( free_gb < MIN_FREE_GB )); then
  echo "硬碟剩 ${free_gb} GB，少於 ${MIN_FREE_GB} GB，停止" >&2
  exit 2
fi
# 其他人的 GPU 運算程式（顯存 > 1 GB）在跑時不錄，避免互相拖慢
busy=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null \
  | awk -F', ' '$2 > 1024 {print $1}' || true)
if [[ -n "$busy" && "${FORCE_GPU:-0}" != "1" ]]; then
  echo "GPU 正被其他程式使用（PID: $busy），停止。確定要跑請設 FORCE_GPU=1" >&2
  exit 3
fi

mkdir -p "$RUN"
echo "輸出目錄：$RUN"

PIDS=()
cleanup() {
  for pid in "${PIDS[@]}"; do
    kill -INT -- "-$pid" 2>/dev/null || true
  done
  sleep 2
  for pid in "${PIDS[@]}"; do
    kill -KILL -- "-$pid" 2>/dev/null || true
  done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

start() {  # start <log> <cmd...>：用新的 process group 啟動，方便整組結束
  local log="$1"; shift
  setsid "$@" >"$RUN/$log" 2>&1 &
  PIDS+=("$!")
}

# --- 場景 -------------------------------------------------------------------
world_args=(--seed "$SEED" --imu-mount "$IMU_MOUNT" --imu-rate "$IMU_RATE" --output "$RUN/world")
[[ "$TEXTURE" == 1 ]] || world_args+=(--no-texture)
[[ "$RECORD_DEPTH" == 1 ]] || world_args+=(--no-depth)
python sim/generate_world.py "${world_args[@]}"
gz sdf -k "$RUN/world.sdf" >/dev/null 2>&1

# --- 啟動模擬 ---------------------------------------------------------------
start gazebo.log gz sim -r -s --headless-rendering "$RUN/world.sdf" -v 2
start bridge.log ros2 run ros_gz_bridge parameter_bridge --ros-args -p config_file:="$ROOT/sim/config/bridge.yaml"
start rsp.log ros2 run robot_state_publisher robot_state_publisher --ros-args \
  -p use_sim_time:=true -p robot_description:="$(< "$RUN/world.urdf")"

python tools/check_topics.py --timeout 90 --min-imu-hz "$(python -c "print(0.9 * $IMU_RATE)")" \
  | tee "$RUN/topic_check.json"

# --- 錄影 -------------------------------------------------------------------
topics=(/clock /camera/image_raw /camera/camera_info /imu/data /sim/truth_odom /tf_static)
[[ "$RECORD_DEPTH" == 1 ]] && topics+=(/sim/depth)
start record.log ros2 bag record --use-sim-time -s mcap \
  --compression-mode message --compression-format zstd \
  --qos-profile-overrides-path "$ROOT/sim/config/rosbag_qos.yaml" \
  -o "$RUN/bag" "${topics[@]}"
REC_PID="${PIDS[-1]}"
sleep 3

set +e
python sim/collect_driver.py --manifest "$RUN/world.json" --laps "$LAPS" --summary "$RUN/drive_summary.json"
drive_rc=$?
set -e

kill -INT -- "-$REC_PID" 2>/dev/null || true
for _ in $(seq 1 30); do
  kill -0 "$REC_PID" 2>/dev/null || break
  sleep 1
done

ros2 bag info "$RUN/bag" | tee "$RUN/bag_info.txt"
du -sh "$RUN/bag" | tee -a "$RUN/bag_info.txt"
echo "駕駛結果：$(cat "$RUN/drive_summary.json" 2>/dev/null || echo 無)"
echo "$RUN" > "$ROOT/outputs/runs/LATEST"
exit "$drive_rc"
