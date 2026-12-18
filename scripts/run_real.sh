#!/usr/bin/env bash
# 實車啟動流程（第一版：手機單目 + ESP32 的 MPU6050 與 TT 馬達，更新紀錄 060）。對應模擬的 run_nav_sim.sh，差別：
#   - 感測器：hw/esp32_bridge.py（/imu/data、/cmd_vel → 馬達、編碼器開時 /wheel/odom）+ phone/phone_bridge.py（/camera/image_raw，手機 IMU 改發 /phone/imu）
#   - 車子尺寸、感測器位置、相機內參：hw/car.yaml → hw/make_car_manifest.py → car.json / car.urdf（取代 world.json）
#   - 建圖圈：人工遙控（另開終端 pixi run python hw/teleop_key.py），繞回出發點、朝出發方向停好後在這裡按 Enter
#   - 深度：DA3 即時單目深度（GPU），沒有 Gazebo 真值深度；沒有真值評估
#   - 全部用系統時間（use_sim_time false）
#
# 用法（pixi 環境內）：
#   ESP32_IP=192.168.x.x pixi run bash scripts/run_real.sh            # 完整：建圖圈 → 導航（RViz 2D Goal Pose 指定目標）
#   ESP32_IP=192.168.x.x RECORD_ONLY=1 pixi run bash scripts/run_real.sh   # 只錄感測器（第一次上車先這樣，回來用 run_openvins.sh 離線跑）
#   FAKE_ESP32=1 RECORD_ONLY=1 ...                                      # 沒有硬體：假 ESP32（手機那邊用 tools/phone_e2e_check.py 模擬）
# 環境變數：ESP32_IP FAKE_ESP32 PHONE_PORT（8443）CAR（hw/car.yaml）RUN_NAME RECORD_ONLY VIEW（1：開 RViz，預設 1）
#   RELOC LOOP LOOP_PG SCAN_MATCH EXCITE（預設都 1 / 2，和模擬的 b59 設定相同）TOPIC_TIMEOUT（等手機連線的秒數，預設 180）
#   RECOVERY_MOTION（090，預設 manual）：VIO 失效時 vio_guard 停車等重新初始化、VIO 回來後才轉發遙控（限速），不自動原地掃描；
#     scan = 模擬的自動原地掃描（12-08 實車上轉圈時 OpenVINS 初始化不了）
#   GUARD（預設 1；0 = 不用 nav/vio_guard.py，指令直接轉給馬達，見 nav/cmd_passthrough.py，072）
#   AUTO（預設 0；1 = 同時開自動駕駛 drive/auto_drive.py，從遙控網頁按「開始自動駕駛」，073）。完整模式（143）只在建圖圈能按，
#     指令走 /cmd_vel_teleop（經過 vio_guard），用它代替搖桿一邊開一邊建圖
#     AUTO_EXPLORE（預設 1，沿牆時併入找灰色區域、掃完回出發點，166；0 = 只沿牆、繞一圈停）
#     AUTO_V（直走速度，預設 0.15 m/s）AUTO_MAX_S（一次最多幾秒；沿牆預設 0 = 不限時、繞一圈自動停，其他預設 30）AUTO_POLICY（模型，預設 outputs/policy/bc_v2/best.pt）
#   REPLAY_BAG（098）：不接硬體，重播實車錄影 <run>/bag 取代 ESP32 與手機；REPLAY_UNTIL 重播到 bag 開始後幾秒、REPLAY_ENTER_AT 播到幾秒時當作按 Enter、REPLAY_CMD_FROM 錄影的遙控 topic
#   ALLOW_UNKNOWN（097，預設 0：規劃不穿越建圖圈沒看過的區域）GOAL_YAW_TOL（097，預設不設 = 不要求終點朝向；之前 0.15）
#   RPP_ANG_ACCEL（096，預設 20）：RPP 原地轉的角加速度上限。實車轉得比指令快，2.0 時指令會被量到的角速度一路拉高
#   STARTUP_GAP_M（091，預設 99 = 停用）：建圖圈起步「VIO 位移和指令積分差」的門檻。實車指令和實際車速不成比例
#     （12-08 VIO 2.59 m、地板里程 2.50 m、指令積分 2.08 m，差 0.5 m 被誤判失效）；「VIO 比指令快」的速度偵測照舊
#   MAP_SIZE_M（091，預設 20）地圖邊長（m，以出發點為中心）
#   EXPLORE（102，預設 0）：1 = Nav2 起來後先自動探索建圖圈沒看到的地方（nav/explore.py：只走已知空地、到視點原地慢轉一圈），
#     補起來的格子鎖進地圖（MAP_SAVE 時也重存 map.npz）再開始導航；EXPLORE_SPIN_RATE（預設 0.25 rad/s 指令）EXPLORE_MAX_VIEWS（預設 4）EXPLORE_VIEW_CLEAR（視點離障礙 / 未知，預設 0.5 m）
#     EXPLORE_BUDGET_S（預設 300）
#   STOP_FRONT_M（122，預設不設 = 模擬的車頭外 3 cm）：碰撞監控前進停止區改成車頭外這麼多公尺（例如 0.15）
#   MAP_SCAN_SAVE=<目錄>（140）：MAP_LOAD 時自動補掃的結果另存成這個地圖包
#   LOOP_MAX_FRAC（138，預設不設 = relocalizer 的 0.06）迴環修正上限佔建圖圈長度的比例
#   APP_FLOW（預設 0；1 = 網頁流程：建圖圈完成後停在「確認地圖」，網頁按自動補掃 / 完成地圖；hw/launcher.py 用）
#   MAP_SAVE=<目錄>（100）：建圖圈結束時存地圖包（keyframes.pkl + map.npz，099）
#   MAP_LOAD=<目錄>（100）：不跑建圖圈，載入地圖包；VIO 起來後走一次恢復，遙控慢慢開到 relocalizer 錨定（等 BOOT_TIMEOUT_S，預設 0 = 不限）再開 Nav2。
#     地圖大小、原點取自 map.npz（MAP_SIZE_M 不作用）；重播時 REPLAY_ENTER_AT 不作用
#   DEPTH_SCALE（089，預設 raw；vio / floor）深度比例來源；MAP_MAX_RANGE（089，預設 1.5 m）建圖用的深度最大距離
#     （12-08 同一條軌跡比較：DA3 原始 1.5 m 時走過的格被標障礙 0%，2.5 m 3.5%、4 m 6.3%）
#   FLOOR（完整模式用，預設 0；1 = 地板視覺里程 tools/floor_odom.py 當輪速計給 OpenVINS（use_wheel、配對 0.12 s，075），
#     另開平面 EKF tools/planar_ekf.py 發 /floor_ekf/odom 並存 floor_ekf.tum（只記錄、不給 Nav2，076）；不能和編碼器同時開）
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export ROS_DOMAIN_ID="${REAL_DOMAIN_ID:-70}"   # 和模擬（66）分開，同一台主機也不會互串
RUN="$ROOT/outputs/real/${RUN_NAME:-real}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN"
echo "輸出目錄：$RUN"
RECORD_ONLY="${RECORD_ONLY:-0}"
AUTO="${AUTO:-0}"
PIXI="$(command -v pixi || echo "$HOME/.pixi/bin/pixi")"
MAP_SAVE="${MAP_SAVE:-}"; MAP_LOAD="${MAP_LOAD:-}"
[[ -n "$MAP_SAVE" && -n "$MAP_LOAD" ]] && { echo "MAP_SAVE 和 MAP_LOAD 不能同時設" >&2; exit 1; }
if [[ -n "$MAP_LOAD" ]]; then for f in keyframes.pkl map.npz; do [[ -f "$MAP_LOAD/$f" ]] || { echo "地圖包缺 $MAP_LOAD/$f" >&2; exit 1; }; done; fi
[[ -n "$MAP_SAVE" ]] && mkdir -p "$MAP_SAVE"
RELOC="${RELOC:-1}"; LOOP="${LOOP:-1}"; LOOP_PG="${LOOP_PG:-1}"; SCAN_MATCH="${SCAN_MATCH:-2}"; EXCITE="${EXCITE:-1}"

PIDS=()
cleanup() {
  for pid in "${PIDS[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
  sleep 3
  for pid in "${PIDS[@]}"; do kill -KILL -- "-$pid" 2>/dev/null || true; done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
start() { local log="$1"; shift; setsid "$@" >"$RUN/$log" 2>&1 & PIDS+=("$!"); }
srv_call() {
  local i
  for i in 1 2 3; do
    timeout 30 ros2 service call "$@" && return 0
    echo "服務呼叫 $1 沒有回應（第 $i 次）" >&2
  done
  return 1
}
set +u
source "$ROOT/third_party/ws/install/setup.bash"
set -u

# --- 車子設定 ---------------------------------------------------------------
python hw/make_car_manifest.py --car "${CAR:-$ROOT/hw/car.yaml}" --out "$RUN/car"
M="$RUN/car/car.json"
jget() { python -c "import json,sys; m=json.load(open('$M')); v=eval(sys.argv[1], {}, {'m': m}); print(*v) if isinstance(v, list) else print(v)" "$1"; }
WHEEL="$(jget "int(m['encoder'].get('enabled', False))")"
FLOOR="${FLOOR:-0}"
[[ "$FLOOR" == 1 && "$WHEEL" == 1 ]] && { echo "FLOOR=1 和編碼器（encoder.enabled）不能同時開（都發 /wheel/odom）" >&2; exit 1; }
[[ "$FLOOR" == 1 && "$RECORD_ONLY" == 1 ]] && echo "RECORD_ONLY=1 時 FLOOR 不作用：即時看用 scripts/view_vio_live.sh（預設開地板里程），離線用 tools/floor_odom.py --bag"

# --- 感測器 -----------------------------------------------------------------
if [[ -n "${REPLAY_BAG:-}" ]]; then
  # 不接硬體重播實車錄影（098）：tools/replay_real.py 取代 esp32_bridge 與 phone_bridge，時間戳換成現在；
  # 錄影的遙控指令（REPLAY_CMD_FROM，094 前是 /cmd_vel_safe）發到 /cmd_vel_teleop。REPLAY_UNTIL：重播到 bag 開始後幾秒
  start replay.log python tools/replay_real.py "$REPLAY_BAG" --until "${REPLAY_UNTIL:-inf}" \
    --cmd-from "${REPLAY_CMD_FROM:-/cmd_vel_safe}" --cmd-to /cmd_vel_teleop \
    ${REPLAY_ENTER_AT:+--mark-at "$REPLAY_ENTER_AT" --mark-file "$RUN/replay_enter"}
elif [[ "${FAKE_ESP32:-0}" == 1 ]]; then
  FAKE_ARGS=(); [[ "$WHEEL" == 1 ]] && FAKE_ARGS=(--wheels)
  start fake_esp32.log python hw/fake_esp32.py "${FAKE_ARGS[@]}"
  ESP32_IP=127.0.0.1
fi
# 127：STALL_BOOST=1 = 推不動時橋接短暫加大 duty（hw/esp32_bridge.py StallBoost），預設關；要有 /wheel/odom
BOOST_ARGS=()
if [[ "${STALL_BOOST:-0}" == 1 ]]; then
  [[ "$FLOOR" == 1 || "$WHEEL" == 1 ]] || { echo "STALL_BOOST=1 需要 FLOOR=1 或編碼器（要有 /wheel/odom）" >&2; exit 1; }
  BOOST_ARGS=(-p stall_boost:=true)
fi
if [[ -z "${REPLAY_BAG:-}" ]]; then
: "${ESP32_IP:?需要 ESP32_IP（韌體開機時序列埠會印出），或 FAKE_ESP32=1，或 REPLAY_BAG}"
start esp32.log python hw/esp32_bridge.py --ros-args -p esp32_ip:="$ESP32_IP" \
  -p track_width:="$(jget "m['track_width']")" -p imu_axes:="$(jget "m['imu']['axes']")" \
  -p imu_rpy_deg:="[$(jget "m['imu']['rpy_in_base_deg']" | tr ' ' ',')]" \
  -p max_wheel_speed:="$(jget "m['esp32'].get('max_wheel_speed', 0.5)")" -p min_duty:="$(jget "m['esp32'].get('min_duty', 0.25)")" \
  -p wheel_radius:="$(jget "m['wheel_radius']")" -p counts_per_rev:="$(jget "m['encoder'].get('counts_per_rev', 1320)")" \
  -p wheel_window_s:="$(jget "m['encoder'].get('window_s', 0.1)")" "${BOOST_ARGS[@]}"
start phone.log python phone/phone_bridge.py --port "${PHONE_PORT:-8443}" --imu-topic /phone/imu \
  --expect-size "$(jget "m['camera']['width']")x$(jget "m['camera']['height']")" \
  --camera-config "$ROOT/$(python -c "import yaml;print(yaml.safe_load(open('${CAR:-$ROOT/hw/car.yaml}'))['camera']['calibration'])")"
fi
start rsp.log ros2 run robot_state_publisher robot_state_publisher --ros-args -p robot_description:="$(< "$RUN/car/car.urdf")"
echo "手機 Chrome 開 phone.log 裡的 https 網址（$(grep -m1 -o 'https://[^ ]*' "$RUN/phone.log" 2>/dev/null || echo "https://<這台主機 IP>:${PHONE_PORT:-8443}")），按開始"
CHECK_ARGS=(--real --timeout "${TOPIC_TIMEOUT:-180}" --min-camera-hz 10); [[ "$WHEEL" == 1 ]] && CHECK_ARGS+=(--wheel)
python tools/check_topics.py "${CHECK_ARGS[@]}" | tee "$RUN/topic_check.json"

BAG_TOPICS=(/imu/data /phone/imu /camera/image_raw /camera/camera_info /cmd_vel /tf_static)
[[ "$WHEEL" == 1 ]] && BAG_TOPICS+=(/wheel/odom /wheel/ticks)
if [[ "$AUTO" == 1 ]]; then
  # 自動駕駛（073）：沒啟用時不發布 /cmd_vel，遙控網頁照常開；網頁按「開始自動駕駛」才開，一次最多 AUTO_MAX_S 秒
  BAG_TOPICS+=(/auto_drive/status /auto_drive/enable)
  start auto_drive.log env ROS_DOMAIN_ID="$ROS_DOMAIN_ID" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_WAIT_POLICY=PASSIVE \
    "$PIXI" run --manifest-path "$ROOT/pixi.toml" -e depth python drive/auto_drive.py --ros-args \
    -p cmd_topic:="$([[ "$RECORD_ONLY" == 1 ]] && echo /cmd_vel || echo /cmd_vel_teleop)" \
    -p car:="${CAR:-$ROOT/hw/car.yaml}" -p v_fwd:="${AUTO_V:-0.15}" -p max_run_s:="$(printf %.1f "${AUTO_MAX_S:-$([[ "${AUTO_WALL:-left}" == left ]] && echo 0 || echo 30)}")" \
    -p follow_wall:="${AUTO_WALL:-left}" -p wall_dist_m:="$(printf %.2f "${AUTO_WALL_M:-0.35}")" \
    -p explore:="$([[ "${AUTO_EXPLORE:-1}" == 1 ]] && echo true || echo false)" \
    -p policy_ckpt:="${AUTO_POLICY:-outputs/policy/bc_v2/best.pt}"
  for _ in $(seq 1 60); do grep -q "就緒" "$RUN/auto_drive.log" 2>/dev/null && break; sleep 1; done
  if grep -q "就緒" "$RUN/auto_drive.log"; then
    echo "自動駕駛已就緒（待命，不會自己開）"
  else
    echo "自動駕駛沒有啟動，看 $RUN/auto_drive.log" >&2
    [[ "$RECORD_ONLY" == 1 ]] && exit 1   # 只錄影模式就是為了它；建圖流程沒有它還能用搖桿開
  fi
fi
if [[ "$RECORD_ONLY" == 1 ]]; then
  # 只錄感測器：遙控直接發 /cmd_vel（沒有 vio_guard）。回來後離線：MANIFEST=$RUN/car/car.json bash scripts/run_openvins.sh $RUN
  start record.log ros2 bag record -s mcap --storage-preset-profile zstd_fast -o "$RUN/bag" "${BAG_TOPICS[@]}"
  # pixi 啟動時會把 ROS_DOMAIN_ID 設回 61（pixi.toml activation），所以要在 pixi 裡面用 env 設（070）
  echo "錄影中。另開終端遙控：pixi run env ROS_DOMAIN_ID=$ROS_DOMAIN_ID python hw/teleop_key.py --topic /cmd_vel"
  echo "  或網頁遙控：pixi run env ROS_DOMAIN_ID=$ROS_DOMAIN_ID python hw/teleop_web.py --topic /cmd_vel ，瀏覽器開 http://<這台主機 IP>:8445"
  [[ "$AUTO" == 1 ]] && echo "  自動駕駛：網頁按「開始自動駕駛」；推搖桿 / 按停車 / 關網頁就停"
  echo "Ctrl+C 結束"
  while true; do sleep 1; done
fi

# --- SLAM、TF、深度、建圖 ---------------------------------------------------
OV_ARGS=(); [[ "$WHEEL" == 1 ]] && OV_ARGS=(--set use_wheel=true)
# 地板速度蓋在兩張畫面中點，OpenVINS 處理新畫面時常只有前一筆（早約 100 ms），配對容許放寬到 0.12 s（075）
[[ "$FLOOR" == 1 ]] && OV_ARGS=(--set use_wheel=true --set wheel_window=0.12)
python tools/make_openvins_config.py --manifest "$M" --out "$RUN/openvins" "${OV_ARGS[@]}" >/dev/null
export OV_BIAS_FILE="$RUN/openvins/bias.txt"
start openvins.log bash -c 'while true; do
  ros2 run ov_msckf run_subscribe_msckf --ros-args -r __ns:=/ov_msckf \
    -p use_sim_time:=false -p verbosity:=WARNING -p use_stereo:=false -p max_cameras:=1 \
    -p publish_global_to_imu_tf:=false -p publish_calibration_tf:=false -p config_path:="$0"
  echo "OpenVINS 結束，1 秒後重啟"; sleep 1
done' "$RUN/openvins/estimator_config.yaml"
if [[ "$FLOOR" == 1 ]]; then
  start floor_odom.log python tools/floor_odom.py --ros-args -p use_sim_time:=false -p manifest:="$M" -p csv:="$RUN/floor_odom.csv"
  start floor_ekf.log python tools/planar_ekf.py --ros-args -p use_sim_time:=false -p manifest:="$M" -p tum:="$RUN/floor_ekf.tum"
  BAG_TOPICS+=(/wheel/odom /floor_ekf/odom)
fi
start tf_bridge.log python nav/slam_tf_bridge.py --ros-args -p use_sim_time:=false \
  -p imu_xyz_in_base:="[$(jget "m['imu']['xyz_in_base']" | tr ' ' ',')]" -p start_xy_yaw:="[0.0, 0.0, 0.0]" \
  -p base_height_m:="$(jget "m['base_height']")"
# 深度比例（089）：raw = 模型輸出的公尺深度直接用（預設）；vio = 用 VIO 特徵點校正（089 前的做法）；floor = 地板逆深度校正。
# 12-08 貼紙測距：DA3 原始 ±15%；VIO 特徵點比例中位 0.68（VIO 本身尺度 1.04，等於把深度縮小約三成）；地板校正 2 m 外高估 1.5–3 倍
case "${DEPTH_SCALE:-raw}" in
  raw)   SCALE_ARGS=(-p rescale:=false) ;;
  vio)   SCALE_ARGS=(-p rescale:=true) ;;
  floor) SCALE_ARGS=(-p floor_manifest:="$M") ;;
  *) echo "DEPTH_SCALE 要是 raw / vio / floor" >&2; exit 2 ;;
esac
start depth_node.log env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_WAIT_POLICY=PASSIVE \
  "$PIXI" run --manifest-path "$ROOT/pixi.toml" -e depth python depth/live_depth_node.py --ros-args -p use_sim_time:=false "${SCALE_ARGS[@]}"
# 地圖大小（091）：以出發點為中心的正方形邊長；之前沒傳，用 live_mapper 預設 9 m（±4.5 m），12-08 房間超出範圍被切掉
MAP_SIZE_M="${MAP_SIZE_M:-20}"
MAP_CELLS="$(python -c "print(int(round($MAP_SIZE_M / 0.05)))")"
MAP_HALF="$(python -c "print(-$MAP_SIZE_M / 2)")"
MAP_ORIGIN="[$MAP_HALF, $MAP_HALF]"
if [[ -n "$MAP_LOAD" ]]; then
  # 載入的地圖格子要和 live_mapper 設定一樣（不然 live_mapper 報錯），直接用 map.npz 的
  read -r MAP_ORIGIN MAP_CELLS < <(python -c "import numpy as np; z=np.load('$MAP_LOAD/map.npz'); o=z['origin_xy']; n=z['size_xy']; print(f'[{o[0]},{o[1]}]', int(n[0]))")
  [[ "$RELOC" == 1 ]] || { echo "MAP_LOAD 要 RELOC=1" >&2; exit 1; }
fi
MAP_WRITE=verified; NAV_LAYER=false
[[ "$SCAN_MATCH" == 2 ]] && { MAP_WRITE=registered_verified; NAV_LAYER=true; }
start mapper.log python nav/live_mapper.py --ros-args -p use_sim_time:=false -p depth_topic:=/camera/depth_est \
  -p freeze_mode:=known -p scan_match:="$SCAN_MATCH" -p map_write:="$MAP_WRITE" -p scan_nav_layer:="$NAV_LAYER" \
  -p live_update:="$([[ "${LIVE_UPDATE:-1}" == 1 ]] && echo true || echo false)" \
  -p depth_dump:="$RUN/nav_depth.npz" -p lap_dump:="$RUN/lap_records.npz" -p max_range:="${MAP_MAX_RANGE:-1.5}" \
  -p origin_xy:="$MAP_ORIGIN" -p size_xy:="[$MAP_CELLS, $MAP_CELLS]" \
  ${MAP_SAVE:+-p map_save:="$MAP_SAVE/map.npz"} ${MAP_LOAD:+-p map_load:="$MAP_LOAD/map.npz"} \
  ${MAP_SCAN_SAVE:+-p scan_save:="$MAP_SCAN_SAVE/map.npz"}
if [[ "$RELOC" == 1 ]]; then
  start reloc.log env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_WAIT_POLICY=PASSIVE \
    "$PIXI" run --manifest-path "$ROOT/pixi.toml" -e depth python nav/relocalizer.py --ros-args -p use_sim_time:=false -p recovery_motion:="${RECOVERY_MOTION:-manual}" \
    -p depth_topic:=/camera/depth_est -p scan_anchor:="$SCAN_MATCH" -p keyframe_dump:="$RUN/lap_keyframes.pkl" \
    -p loop_posegraph:="$([[ "$LOOP_PG" == 1 ]] && echo true || echo false)" \
    ${LOOP_MAX_FRAC:+-p loop_max_frac:="$LOOP_MAX_FRAC"} \
    ${RELOC_PARAMS:-} \
    ${BOOT_WINDOW_S:+-p boot_window_s:="$(printf %.1f "$BOOT_WINDOW_S")"} \
    ${MAP_SAVE:+-p map_save:="$MAP_SAVE/keyframes.pkl"} ${MAP_LOAD:+-p map_load:="$MAP_LOAD/keyframes.pkl"}
fi
# 流程階段（101）：寫進 $RUN/phase、tools/app_phase.py 發布 /app/phase 給遙控網頁；網頁按鈕的 /app/command 寫進 $RUN/app_command
echo starting > "$RUN/phase"
start app_phase.log python tools/app_phase.py --phase-file "$RUN/phase" --command-file "$RUN/app_command"
start pose_logger.log python tools/pose_logger.py --topic /slam/odom --type odometry --out "$RUN/slam_base.tum" --stats "$RUN/pose_logger.json"
# 123：卡住判斷（vio_guard StallCheck）用地板里程或編碼器的 /wheel/odom；兩個都沒有時不判斷（照舊當成 VIO 失效）
STALL_ARGS=(); [[ "$FLOOR" == 1 || "$WHEEL" == 1 ]] && STALL_ARGS=(-p stall_topic:=/wheel/odom)
if [[ "${GUARD:-1}" == 1 ]]; then
  start vio_guard.log python nav/vio_guard.py --ros-args -p use_sim_time:=false \
    -p openvins_match:="config_path:=$RUN/openvins/estimator_config.yaml" -p recovery_motion:="${RECOVERY_MOTION:-manual}" \
    -p input_topics:="/imu/data,/camera/camera_info" \
    -p startup_gap_m:="${STARTUP_GAP_M:-99.0}" -p start_unanchored:="$([[ -n "$MAP_LOAD" ]] && echo true || echo false)" \
    "${STALL_ARGS[@]}" ${GUARD_PARAMS:-}
else
  # GUARD=0（072）：不經過 vio_guard，遙控 / Nav2 指令直接給馬達；VIO 失效時不會停車、不會自己原地掃描，要有人看著
  start vio_guard.log python nav/cmd_passthrough.py
  echo "VIO 監測關閉（GUARD=0）：VIO 發散時車子不會自動停"
fi
start record.log ros2 bag record -s mcap --storage-preset-profile zstd_fast -o "$RUN/bag" "${BAG_TOPICS[@]}" \
  /slam/odom /cmd_vel_safe /cmd_vel_teleop /cmd_vel_nav /map /reloc/correction /reloc/anchor /vio_guard/state /local_costmap/costmap /global_costmap/costmap /plan
if [[ "${VIEW:-1}" == 1 ]]; then
  start view.log env NO_GAZEBO=1 INTERACTIVE=1 USE_SIM_TIME=false NAV_DOMAIN_ID="$ROS_DOMAIN_ID" bash scripts/view_sim.sh
fi

if [[ -z "$MAP_LOAD" ]]; then
echo mapping > "$RUN/phase"
# --- 建圖圈（人工遙控）-------------------------------------------------------
echo
echo "建圖圈：車子靜止 2 秒讓 VIO 初始化後，另開終端遙控（pixi run env ROS_DOMAIN_ID=$ROS_DOMAIN_ID python hw/teleop_key.py；或 hw/teleop_web.py）"
echo "  遙控要發 /cmd_vel_teleop（兩個遙控程式的預設，不要加 --topic /cmd_vel：那會繞過 vio_guard；VIO 失效恢復時只轉發這個，094）"
echo "  慢慢沿房間繞一圈（不要原地快轉），回到出發點、朝出發時的方向停好，再回到這裡按 Enter"
echo "  （沒回到出發點也可以：途中經過走過的地方時找到的迴環會在按 Enter 約 6 秒後用上，更新紀錄 081）"
echo "  也可以在遙控網頁按「建圖圈完成」（101）"
if [[ -n "${REPLAY_BAG:-}" && -n "${REPLAY_ENTER_AT:-}" ]]; then
  # 重播（098）：播到 REPLAY_ENTER_AT 秒時當作按 Enter
  until [[ -f "$RUN/replay_enter" ]]; do sleep 1; done; echo "（重播：第 $REPLAY_ENTER_AT 秒，當作按 Enter）"
else
  while :; do
    grep -qx finish_lap "$RUN/app_command" 2>/dev/null && { echo "（遙控網頁：建圖圈完成）"; break; }
    if read -r -t 1 _; then break; elif (( $? <= 128 )); then sleep 1; fi   # 逾時 > 128；沒有終端（EOF）時只等網頁
  done
fi
echo loop_closing > "$RUN/phase"
if [[ "$RELOC" == 1 && "$LOOP" == 1 ]]; then
  srv_call /relocalizer/close_loop std_srvs/srv/Trigger | tail -1
  # 等迴環修正的結果（最多 20 s；回到起點的迴環量測要 3 次一致，沒回到起點時 6 s 後改用途中的迴環）
  python tools/wait_loop_closed.py "$RUN/loop_closure.json" --timeout 20
  if grep -q '"center"' "$RUN/loop_closure.json"; then
    # live_mapper 用修正後的位姿重建地圖（12-02 第 3 輪 2318 張 082 之前 31 s、之後 7 s）：重建完才開始定位（relocalizer 拿當時的 /map 當掃描比對的參考）、
    # 鎖地圖（081；之前固定等 5 s，重建還沒完成）
    for _ in $(seq 1 120); do grep -q "重建地圖" "$RUN/mapper.log" 2>/dev/null && break; sleep 1; done
    sleep 1
  fi
fi
[[ "$RELOC" == 1 ]] && srv_call /relocalizer/localize std_srvs/srv/SetBool "{data: true}" | tail -1
srv_call /live_mapper/freeze std_srvs/srv/SetBool "{data: true}" | tail -1
else
  # --- 載入地圖包（100）：開機定位 ------------------------------------------
  echo boot_localizing > "$RUN/phase"
  [[ "${GUARD:-1}" == 1 ]] || echo "GUARD=0：沒有 vio_guard 觸發開機定位，relocalizer 不會錨定" >&2
  echo
  echo "載入地圖包 $MAP_LOAD：車子靜止 2 秒讓 VIO 初始化，之後 vio_guard 進入「載入地圖包：開機定位」"
  echo "  VIO 不重啟、停車等錨定；可以限速遙控（/cmd_vel_teleop）慢慢開到建圖時走過、看得到的地方；錨定前不會開 Nav2"
  t_boot=$(date +%s); n=0
  until grep -q "發布新錨點" "$RUN/reloc.log" 2>/dev/null; do
    sleep 1; n=$((n + 1))
    (( n % 30 == 0 )) && echo "  還沒錨定（${n} s）"
    if (( ${BOOT_TIMEOUT_S:-0} > 0 && n >= BOOT_TIMEOUT_S )); then
      echo "{\"boot_anchor_wall_s\": null}" > "$RUN/boot_localize.json"; echo "開機定位逾時（${BOOT_TIMEOUT_S} s）" >&2; exit 1
    fi
  done
  echo "{\"boot_anchor_wall_s\": $(( $(date +%s) - t_boot ))}" > "$RUN/boot_localize.json"
  echo "開機定位完成（$(( $(date +%s) - t_boot )) s）：$(grep -m1 "發布新錨點" "$RUN/reloc.log" | grep -o "發布新錨點.*")"
  sleep 3   # 等 tf_bridge 套用、vio_guard 回到 ok
fi

# --- Nav2 -------------------------------------------------------------------
echo nav_starting > "$RUN/phase"
sed -e "s|__BT_XML__|$ROOT/nav/config/navigate_to_pose.xml|" -e "s|use_sim_time: true|use_sim_time: false|" \
    "$ROOT/nav/config/nav2_params.yaml" > "$RUN/nav2_params.yaml"
# 150：手機左右端各離車子中線 8 cm（使用者量的），和 footprint 寬度相同、沒有餘裕，實車勾到障礙物。
# 規劃用的 footprint 左右各多留 FOOT_SIDE_MARGIN_M（0.03 沒有量測依據）；car.json 和 TF 不變
FOOT="$(python -c "import json; m=float('${FOOT_SIDE_MARGIN_M:-0.03}'); print([[x, round(y + (m if y > 0 else -m), 3)] for x, y in json.load(open('$M'))['footprint']])")"
sed -i "s|      footprint: \".*\"\(.*\)$|      footprint: \"$FOOT\"\1|" "$RUN/nav2_params.yaml"
# 097：預設和模擬一樣不穿越 unknown、不要求終點朝向。12-08 full093 第 1 個目標路線改穿建圖圈沒看過的區域、繞進死角（095）；
# 第 5 次 VIO 失效前就是到達後轉向終點朝向的原地轉（096）。ALLOW_UNKNOWN=1、GOAL_YAW_TOL=0.15 是 060–096 的實車設定
[[ "${ALLOW_UNKNOWN:-0}" == 1 ]] && sed -i "s|      allow_unknown: false|      allow_unknown: true|" "$RUN/nav2_params.yaml"
[[ -n "${GOAL_YAW_TOL:-}" ]] && sed -i "s|      yaw_goal_tolerance: 6.28 .*$|      yaw_goal_tolerance: $GOAL_YAW_TOL|" "$RUN/nav2_params.yaml"
# RPP 原地轉的輸出被夾在「量到的角速度 ± max_angular_accel × 0.05 s」：實車轉得比指令快（指令 0.77 → 實際 0.90），
# 2.0 時指令一路被拉高（0.77 → 1.07 → 1.38 rad/s），12-08 full093 原地轉 18% 超過 0.8、最大 2.02，第 5 次 VIO 失效前到 1.47（更新紀錄 096）
# 148：實車的障礙物高度門檻（離地，公尺）。模擬設定是 0.08（collision monitor 在 base_link 座標 = 離地 12 cm，撞到辦公椅底座）。
# 12-17 現場量一次：估出的地板在 -0.065～-0.049 m，0.8 m 內沒有地板點高過 0.02 m
OBST_MIN_H="${OBST_MIN_H:-0.01}"
MONITOR_MIN_H="$(python -c "import json; print(round($OBST_MIN_H - json.load(open('$M'))['base_height'], 3))")"
sed -i "s|          min_obstacle_height: 0.08$|          min_obstacle_height: $OBST_MIN_H|; s|      min_height: 0.08$|      min_height: $MONITOR_MIN_H|" "$RUN/nav2_params.yaml"
grep -q "      min_height: $MONITOR_MIN_H$" "$RUN/nav2_params.yaml" || { echo "nav2_params 的障礙物高度沒改到" >&2; exit 1; }
# 163：高度門檻也濾掉了地板點，東西移走後後面只剩地板，障礙層的舊標記清不掉。加一個只用來清除、不濾地板的來源
python - "$RUN/nav2_params.yaml" <<'PY'
import re, sys
s = open(sys.argv[1]).read()
block = re.compile(r"(        observation_sources: depth_points\n        depth_points:\n          topic: (\S+)[^\n]*\n(?:          [^\n]*\n)+)")
def add(m):
    return (m[1].replace("observation_sources: depth_points", "observation_sources: depth_points depth_clear")
            + f"        depth_clear:\n          topic: {m[2]}\n          data_type: \"PointCloud2\"\n          marking: false\n          clearing: true\n"
              "          min_obstacle_height: -0.3\n          max_obstacle_height: 1.0\n          raytrace_max_range: 3.0\n")
s, n = block.subn(add, s)
assert n == 2, f"障礙層清除來源只改到 {n} 處"
open(sys.argv[1], "w").write(s)
PY
sed -i "s|      max_angular_accel: 2.0$|      max_angular_accel: ${RPP_ANG_ACCEL:-20.0}|" "$RUN/nav2_params.yaml"
grep -q "max_angular_accel: ${RPP_ANG_ACCEL:-20.0}$" "$RUN/nav2_params.yaml" || { echo "nav2_params 的 max_angular_accel 沒改到" >&2; exit 1; }
sed -i "s|    cmd_vel_out_topic: cmd_vel$|    cmd_vel_out_topic: cmd_vel_safe|" "$RUN/nav2_params.yaml"
# STOP_FRONT_M（122）：碰撞監控前進時的停止區改成車頭（footprint 最前端）外這麼多公尺，寬度不變；不設 = 原本的 0.24（模擬車頭外 3 cm）
if [[ -n "${STOP_FRONT_M:-}" ]]; then
  STOP_X="$(python -c "import json; f=json.load(open('$M'))['footprint']; print(round(max(p[0] for p in f) + float('$STOP_FRONT_M'), 3))")"
  sed -i "s|        points: \"\[\[0.24, 0.17\], \[0.24, -0.17\], \[0.10, -0.17\], \[0.10, 0.17\]\]\" .*$|        points: \"[[$STOP_X, 0.17], [$STOP_X, -0.17], [0.10, -0.17], [0.10, 0.17]]\"   # 車頭外 STOP_FRONT_M=$STOP_FRONT_M m|" "$RUN/nav2_params.yaml"
  grep -q "\[\[$STOP_X, 0.17\]" "$RUN/nav2_params.yaml" || { echo "nav2_params 的前進停止區沒改到" >&2; exit 1; }
  echo "碰撞監控前進停止區：車頭外 $STOP_FRONT_M m（x ≤ $STOP_X）"
fi
if [[ "$EXCITE" == 1 ]]; then
  sed -i "s|    cmd_vel_in_topic: cmd_vel_nav|    cmd_vel_in_topic: cmd_vel_exc|" "$RUN/nav2_params.yaml"
  start excitation.log python nav/excitation.py --ros-args -p use_sim_time:=false
fi
grep -q "use_sim_time: true" "$RUN/nav2_params.yaml" && { echo "nav2_params 還有 use_sim_time: true" >&2; exit 1; }
nav2_ready() {  # bt_navigator 進入 active 才算就緒（115：之前等 60 s 不管成不成功都往下走，卡住時網頁點目標沒反應）
  for _ in $(seq 1 60); do
    timeout -k 5 10 ros2 lifecycle get /bt_navigator 2>/dev/null | grep -q "^active" && return 0
    sleep 1
  done
  return 1
}
start nav2.log ros2 launch "$ROOT/nav/launch/nav.launch.py" params_file:="$RUN/nav2_params.yaml" use_sim_time:=false
NAV2_PID="${PIDS[-1]}"
for try in $(seq 2 "${NAV2_TRIES:-3}") ok; do
  nav2_ready && break
  [[ "$try" == ok ]] && { echo "警告：Nav2 試了 ${NAV2_TRIES:-3} 次仍未就緒，導航目標不會動；看 $RUN/nav2*.log" | tee -a "$RUN/nav2_restart.txt"; break; }
  echo "Nav2 60 秒內沒有就緒，重新啟動（第 $try 次）" | tee -a "$RUN/nav2_restart.txt"
  kill -TERM -- "-$NAV2_PID" 2>/dev/null || true
  sleep 5
  kill -KILL -- "-$NAV2_PID" 2>/dev/null || true
  start "nav2_retry$try.log" ros2 launch "$ROOT/nav/launch/nav.launch.py" params_file:="$RUN/nav2_params.yaml" use_sim_time:=false
  NAV2_PID="${PIDS[-1]}"
done
timeout 20 ros2 topic pub --once /vio_guard/nav_started std_msgs/msg/Empty "{}" > /dev/null 2>&1 || true
app_commands() { local c; c=$(grep -cx "$1" "$RUN/app_command" 2>/dev/null || true); echo "${c:-0}"; }   # 網頁按過幾次這個流程指令
explore_stopped() {   # 最後一次「自動補掃」之後有沒有按過停車（剛按下補掃、還沒開始就按停車也算）
  awk '/^explore$/{s=0} /^stop_explore$/{s=1} END{exit !s}' "$RUN/app_command" 2>/dev/null
}
run_explore() {
  # 補死角（102）：只走已知空地（探索時 allow_unknown false，結束改回原值）、到視點原地慢轉一圈；VIO 恢復中會等
  echo exploring > "$RUN/phase"
  # 140：載入地圖後補掃的結果另存一份地圖包（map.npz 由 live_mapper 凍結時寫，關鍵幀沿用原本的）
  if [[ -n "$MAP_LOAD" && -n "${MAP_SCAN_SAVE:-}" ]]; then mkdir -p "$MAP_SCAN_SAVE"; cp "$MAP_LOAD/keyframes.pkl" "$MAP_SCAN_SAVE/keyframes.pkl"; fi
  echo "探索建圖圈沒看到的地方（最多 ${EXPLORE_MAX_VIEWS:-4} 個視點、${EXPLORE_BUDGET_S:-300} s）：車子會自己開，要有人看著，急停直接切馬達電源"
  # 130+：背景執行，遙控網頁按停車 / 推搖桿送 stop_explore 時結束探索並取消目前的 Nav2 目標（只取消目標的話探索會接著送下一個）
  setsid timeout -k 10 $(( ${EXPLORE_BUDGET_S:-300} * 3 + 60 )) python nav/explore.py --wall-time --out "$RUN/explore.json" \
    --spin-rate "${EXPLORE_SPIN_RATE:-0.25}" --view-clear "${EXPLORE_VIEW_CLEAR:-0.5}" --max-views "${EXPLORE_MAX_VIEWS:-4}" --budget-s "${EXPLORE_BUDGET_S:-300}" >> "$RUN/explore.log" 2>&1 &
  local pid=$!
  PIDS+=("$pid")
  while kill -0 "$pid" 2>/dev/null; do
    if explore_stopped; then
      echo "遙控要求停止探索"
      kill -TERM -- "-$pid" 2>/dev/null || true
      timeout 20 ros2 service call /navigate_to_pose/_action/cancel_goal action_msgs/srv/CancelGoal "{}" > /dev/null 2>&1 || true
      break
    fi
    sleep 0.5
  done
  wait "$pid" 2>/dev/null || true
  tail -1 "$RUN/explore.log"
  srv_call /live_mapper/freeze std_srvs/srv/SetBool "{data: true}" | tail -1
  [[ "$RELOC" == 1 ]] && srv_call /relocalizer/localize std_srvs/srv/SetBool "{data: true}" | tail -1
}
if [[ "${APP_FLOW:-0}" == 1 && -z "$MAP_LOAD" ]]; then
  # 網頁流程：建圖圈完成後先看地圖，可以按「自動補掃」任意次，按「完成地圖」才存檔進導航
  seen_explore=$(app_commands explore)
  echo review > "$RUN/phase"
  echo "確認地圖：遙控網頁按「自動補掃」或「完成地圖」"
  until (( $(app_commands confirm_map) > 0 )); do
    if (( $(app_commands explore) > seen_explore )); then
      run_explore
      seen_explore=$(app_commands explore)
      echo review > "$RUN/phase"
    fi
    sleep 1
  done
  srv_call /live_mapper/freeze std_srvs/srv/SetBool "{data: true}" | tail -1
  [[ "$RELOC" == 1 ]] && srv_call /relocalizer/localize std_srvs/srv/SetBool "{data: true}" | tail -1
elif [[ "${EXPLORE:-0}" == 1 ]]; then
  run_explore
fi
echo navigating > "$RUN/phase"
echo "導航：在遙控網頁的地圖上點目標（101），或在 RViz 用 2D Goal Pose（按住目標點、往車頭方向拖、放開）指定目標（要在建圖圈看過的可通行區，097 起不穿越未知區）；Ctrl+C 結束（急停：直接切馬達電源）"
setsid python nav/goal_marker.py --out "$RUN/goals_log.json" --wall-time &   # 輸出照舊印在終端機
GOAL_PID=$!; PIDS+=("$GOAL_PID")   # 139：納入 cleanup，收到 TERM 時一起結束
trap 'kill -INT "$GOAL_PID" 2>/dev/null' INT
if [[ "${APP_FLOW:-0}" == 1 && -n "$MAP_LOAD" ]]; then
  # 140：載入的地圖也能在網頁按「自動補掃」；平常照樣點目標導航
  seen_explore=$(app_commands explore)
  echo navigating_loaded > "$RUN/phase"
  while kill -0 "$GOAL_PID" 2>/dev/null; do
    if (( $(app_commands explore) > seen_explore )); then
      run_explore
      seen_explore=$(app_commands explore)
      echo navigating_loaded > "$RUN/phase"
    fi
    sleep 1
  done
fi
wait "$GOAL_PID"; wait "$GOAL_PID" 2>/dev/null || true
trap - INT
echo "結束，輸出在 $RUN"
