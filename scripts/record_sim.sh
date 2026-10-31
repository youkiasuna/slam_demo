#!/usr/bin/env bash
# 產生場景 → 啟動 Gazebo → 橋接 → 錄影 → 資料收集駕駛 → 收尾。
# 在 pixi 環境內執行：pixi run record
# 可用環境變數調整：SEED IMU_MOUNT IMU_RATE TEXTURE LAPS STYLE SPEED RECORD_DEPTH RUN_NAME FORCE_GPU
#                   CAMERA_RATE STEREO_BASELINE（m，> 0 時多錄右相機 /camera_right/image_raw，更新紀錄 056）
#                   CAMERA_HFOV（水平視角 rad，預設 1.2；1.40 ≈ WIT 相機 80°，059）
#                   TEXTURE_DENSITY（紋理色塊保留比例 0–1，預設 1；0.2 ≈ 素面房間加少量家具，059）
set -euo pipefail
# 同時跑多個模擬時，每個給不同的 REC_DOMAIN_ID；Gazebo 本身也要用不同的 partition，否則感測器話題會互串
export ROS_DOMAIN_ID="${REC_DOMAIN_ID:-$ROS_DOMAIN_ID}"
export GZ_PARTITION="${GZ_PARTITION:-slam_demo_$ROS_DOMAIN_ID}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SEED="${SEED:-42}"
IMU_MOUNT="${IMU_MOUNT:-chassis}"
IMU_RATE="${IMU_RATE:-200}"
TEXTURE="${TEXTURE:-1}"
TEXTURE_DENSITY="${TEXTURE_DENSITY:-1}"
LAPS="${LAPS:-2}"
# 預設：轉角走圓弧、強加減速激勵（加速度振幅約 0.28 m/s²，約為加速度計噪聲的 2.5 倍）
STYLE="${STYLE:-smooth}"
SPEED="${SPEED:-0.05 0.32 3.0}"  # 最低 最高 週期
RECORD_DEPTH="${RECORD_DEPTH:-0}"
CAMERA_RATE="${CAMERA_RATE:-20}"
STEREO_BASELINE="${STEREO_BASELINE:-0}"
CAMERA_HFOV="${CAMERA_HFOV:-1.2}"
is_stereo=$(python -c "print(int(float('$STEREO_BASELINE') > 0))")
RUN_NAME="${RUN_NAME:-seed${SEED}_${IMU_MOUNT}_imu${IMU_RATE}_${STYLE}$([[ $TEXTURE == 1 ]] || echo _plain)$([[ $is_stereo == 0 ]] || echo _stereo)}"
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

# 注意：非互動式 bash 放到背景的程式會忽略 SIGINT，所以一律用 SIGTERM 讓它們正常收尾
PIDS=()
cleanup() {
  for pid in "${PIDS[@]}"; do
    kill -TERM -- "-$pid" 2>/dev/null || true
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
world_args=(--seed "$SEED" --imu-mount "$IMU_MOUNT" --imu-rate "$IMU_RATE" --camera-rate "$CAMERA_RATE" --camera-hfov "$CAMERA_HFOV"
            --stereo-baseline "$STEREO_BASELINE" --output "$RUN/world")
[[ "$TEXTURE" == 1 ]] || world_args+=(--no-texture)
[[ "$TEXTURE_DENSITY" == 1 ]] || world_args+=(--texture-density "$TEXTURE_DENSITY")
[[ "$RECORD_DEPTH" == 1 ]] || world_args+=(--no-depth)
python sim/generate_world.py "${world_args[@]}"
gz sdf -k "$RUN/world.sdf" >/dev/null 2>&1

# --- 啟動模擬 ---------------------------------------------------------------
start gazebo.log gz sim -r -s --headless-rendering "$RUN/world.sdf" -v 2
start bridge.log ros2 run ros_gz_bridge parameter_bridge --ros-args -p config_file:="$ROOT/sim/config/bridge.yaml"
start rsp.log ros2 run robot_state_publisher robot_state_publisher --ros-args \
  -p use_sim_time:=true -p robot_description:="$(< "$RUN/world.urdf")"

check_args=(--min-imu-hz "$(python -c "print(0.9 * $IMU_RATE)")" --min-camera-hz "$(python -c "print(0.9 * $CAMERA_RATE)")")
[[ "$is_stereo" == 0 ]] || check_args+=(--stereo)
python tools/check_topics.py --timeout 90 "${check_args[@]}" | tee "$RUN/topic_check.json"

# --- 錄影 -------------------------------------------------------------------
# /wheel/joint_states：後輪角度，給 run_openvins.sh OV_WHEEL=1 的模擬編碼器（更新紀錄 058；058 提交時漏了這個話題，
# 059 第一次錄的 80° 視角 / 低紋理因此沒有輪速、mono_wheel 等於 mono，更新紀錄 059）
topics=(/clock /camera/image_raw /camera/camera_info /imu/data /sim/truth_odom /tf_static /wheel/joint_states)
[[ "$RECORD_DEPTH" == 1 ]] && topics+=(/sim/depth)
QOS="$ROOT/sim/config/rosbag_qos.yaml"
if [[ "$is_stereo" == 1 ]]; then
  topics+=(/camera_right/image_raw)
  # 雙目時影像改用 reliable（和橋接端相同）：兩路影像用 best effort 錄，左相機掉約 25%，Gazebo 端其實完整（更新紀錄 056）
  python -c "import yaml,sys; q=yaml.safe_load(open(sys.argv[1])); q.pop('/camera/image_raw', None); yaml.safe_dump(q, open(sys.argv[2], 'w'))" \
    "$QOS" "$RUN/rosbag_qos.yaml"
  QOS="$RUN/rosbag_qos.yaml"
fi
# 用 MCAP 寫入端的區塊壓縮；rosbag2 的逐筆壓縮來不及處理 20 Hz 影像，佇列滿了會丟訊息
start record.log ros2 bag record --use-sim-time -s mcap --storage-preset-profile zstd_fast \
  --qos-profile-overrides-path "$QOS" \
  -o "$RUN/bag" "${topics[@]}"
REC_PID="${PIDS[-1]}"
sleep 3

set +e
python sim/collect_driver.py --manifest "$RUN/world.json" --laps "$LAPS" --style "$STYLE" --speed $SPEED --summary "$RUN/drive_summary.json"
drive_rc=$?
set -e

kill -TERM -- "-$REC_PID" 2>/dev/null || true
for _ in $(seq 1 120); do
  kill -0 "$REC_PID" 2>/dev/null || break
  sleep 1
done
if kill -0 "$REC_PID" 2>/dev/null; then
  echo "錄影程式 120 秒內沒有正常結束" >&2
fi

echo "$RUN" > "$ROOT/outputs/runs/LATEST"
echo "駕駛結果：$(cat "$RUN/drive_summary.json" 2>/dev/null || echo 無)"
set +e
ros2 bag info "$RUN/bag" > "$RUN/bag_info.txt" 2>&1
du -sh "$RUN/bag" >> "$RUN/bag_info.txt"
python tools/check_bag.py --bag "$RUN/bag" --manifest "$RUN/world.json" --out "$RUN/bag_check.json"
bag_rc=$?
set -e
if (( bag_rc != 0 )); then
  # 標記為不完整，run_matrix 不會把它當成可用錄影
  python -c "import json,sys; p=sys.argv[1]; d=json.load(open(p)); d['result']='bag_incomplete'; json.dump(d, open(p,'w'), indent=2)" \
    "$RUN/drive_summary.json" || true
  exit 5
fi
exit "$drive_rc"
