#!/usr/bin/env bash
# 實車只錄影模式（scripts/run_real.sh 的 RECORD_ONLY=1，可加 AUTO=1）跑著時，另外開即時 OpenVINS + 原地轉 / 靜止提示 + RViz，
# 在訓練機螢幕看 SLAM（074）。MAP=1（預設）再加 slam_tf_bridge + 即時單目深度 + 柵格建圖（nav/live_mapper.py，不凍結、不導航），
# RViz 看 /map；SLAM 輸出另錄 <輸出>/slam_bag，結束時地圖存 <輸出>/map.pgm / map.yaml（nav2 map_saver）。
# MAP=0：只看 VIO（軌跡、特徵點、特徵追蹤畫面）。DEPTH=da3：深度改用 DA3（預設 student_real，比較輕）。
#   - 不發布 /cmd_vel、不影響錄影與自動駕駛；VIO 只拿來看，不拿來開車
#   - 提示：nav/cmd_passthrough.py 改聽 /cmd_vel（自動駕駛與遙控網頁都發到這裡），它轉送的指令改送 /vio_live/cmd_echo（不進馬達）
#   - OpenVINS 結束（發散時可以手動 kill 它）會自己在 1 秒後重啟；位姿存 <輸出>/vio.tum
#   - FLOOR=1（預設，075 / 076）：地板視覺里程 tools/floor_odom.py 發 /wheel/odom 當輪速計給 OpenVINS（配對 0.12 s），
#     平面 EKF tools/planar_ekf.py（地板 + 陀螺儀，不靠 VIO）發 /floor_ekf/odom；存 floor_odom.csv、floor_ekf.tum（正式）、
#     floor_ekf_live.tum（即時發布的）。FLOOR=0 = 074 的純 VIO。car.json 開了編碼器時不能用
# 用法（pixi 環境內）：
#   pixi run bash scripts/view_vio_live.sh outputs/real/<run_real 的輸出目錄>
#   VIEW=0：不開 RViz；DISPLAY 預設 :0；MAP_SIZE_M（地圖邊長，預設 20，車子出發點在中間）
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
RUN="$(cd "${1:?要給 run_real.sh 的輸出目錄（裡面有 car/car.json）}" && pwd)"
[[ -f "$RUN/car/car.json" ]] || { echo "$RUN/car/car.json 不存在" >&2; exit 1; }
export ROS_DOMAIN_ID="${REAL_DOMAIN_ID:-70}"
export DISPLAY="${DISPLAY:-:0}"
if [[ -z "${XAUTHORITY:-}" && -f "/run/user/$(id -u)/gdm/Xauthority" ]]; then
  export XAUTHORITY="/run/user/$(id -u)/gdm/Xauthority"
fi
OUT="$RUN/vio_live_$(date +%H%M%S)"
mkdir -p "$OUT"
echo "輸出：$OUT"

PIDS=()
cleanup() {
  for pid in "${PIDS[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
  sleep 2
  for pid in "${PIDS[@]}"; do kill -KILL -- "-$pid" 2>/dev/null || true; done
}
save_map() {
  [[ "${MAP:-1}" == 1 ]] || return 0
  echo "存地圖到 $OUT/map …"
  timeout 30 ros2 run nav2_map_server map_saver_cli -f "$OUT/map" --ros-args -p save_map_timeout:=10.0 >"$OUT/map_saver.log" 2>&1 \
    && echo "地圖已存：$OUT/map.pgm" || echo "存地圖失敗，看 $OUT/map_saver.log"
}
trap 'save_map; cleanup' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
start() { local log="$1"; shift; setsid "$@" >"$OUT/$log" 2>&1 & PIDS+=("$!"); }
set +u
source "$ROOT/third_party/ws/install/setup.bash"
set -u

FLOOR="${FLOOR:-1}"
ENC="$(python -c "import json; print(int(json.load(open('$RUN/car/car.json'))['encoder'].get('enabled', False)))")"
[[ "$FLOOR" == 1 && "$ENC" == 1 ]] && { echo "car.json 開了編碼器（/wheel/odom），不能再開地板里程：FLOOR=0" >&2; exit 1; }
OV_ARGS=(); [[ "$FLOOR" == 1 ]] && OV_ARGS=(--set use_wheel=true --set wheel_window=0.12)
python tools/make_openvins_config.py --manifest "$RUN/car/car.json" --out "$OUT/openvins" "${OV_ARGS[@]}" >/dev/null
export OV_BIAS_FILE="$OUT/openvins/bias.txt"

MAP="${MAP:-1}"
# 建圖模式的 TF 由 slam_tf_bridge 發布（map → odom → base_link、vio_global），OpenVINS 自己不發；只看 VIO 時讓 OpenVINS 發 global → imu
OV_TF=true; [[ "$MAP" == 1 ]] && OV_TF=false
start openvins.log bash -c 'while true; do
  ros2 run ov_msckf run_subscribe_msckf --ros-args -r __ns:=/ov_msckf \
    -p use_sim_time:=false -p verbosity:=WARNING -p use_stereo:=false -p max_cameras:=1 \
    -p publish_global_to_imu_tf:="$1" -p publish_calibration_tf:=false -p config_path:="$0"
  echo "OpenVINS 結束，1 秒後重啟"; sleep 1
done' "$OUT/openvins/estimator_config.yaml" "$OV_TF"
start hints.log python nav/cmd_passthrough.py --ros-args -r /cmd_vel_safe:=/cmd_vel -r /cmd_vel:=/vio_live/cmd_echo
start pose.log python tools/pose_logger.py --topic /ov_msckf/poseimu --type pose_cov --out "$OUT/vio.tum" --stats "$OUT/pose_stats.json"
FLOOR_TOPICS=()
if [[ "$FLOOR" == 1 ]]; then
  start floor_odom.log python tools/floor_odom.py --ros-args -p use_sim_time:=false -p manifest:="$RUN/car/car.json" -p csv:="$OUT/floor_odom.csv"
  start floor_ekf.log python tools/planar_ekf.py --ros-args -p use_sim_time:=false -p manifest:="$RUN/car/car.json" -p tum:="$OUT/floor_ekf.tum"
  start floor_ekf_pose.log python tools/pose_logger.py --topic /floor_ekf/odom --type odometry --out "$OUT/floor_ekf_live.tum"
  FLOOR_TOPICS=(/wheel/odom /floor_ekf/odom)
fi
RVIZ_CFG="$ROOT/nav/config/vio_live.rviz"
if [[ "$MAP" == 1 ]]; then
  M="$RUN/car/car.json"
  jget() { python -c "import json,sys; m=json.load(open('$M')); v=eval(sys.argv[1], {}, {'m': m}); print(*v) if isinstance(v, list) else print(v)" "$1"; }
  start tf_bridge.log python nav/slam_tf_bridge.py --ros-args -p use_sim_time:=false \
    -p imu_xyz_in_base:="[$(jget "m['imu']['xyz_in_base']" | tr ' ' ',')]" -p start_xy_yaw:="[0.0, 0.0, 0.0]" \
    -p base_height_m:="$(jget "m['base_height']")"
  DEPTH_ARGS=(-p student_ckpt:=outputs/distill/student_real/best.pt); [[ "${DEPTH:-student}" == da3 ]] && DEPTH_ARGS=(-p student_ckpt:=)
  PIXI="$(command -v pixi || echo "$HOME/.pixi/bin/pixi")"
  start depth_node.log env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_WAIT_POLICY=PASSIVE \
    "$PIXI" run --manifest-path "$ROOT/pixi.toml" -e depth python depth/live_depth_node.py --ros-args -p use_sim_time:=false "${DEPTH_ARGS[@]}" \
    -p floor_manifest:="$M"   # 公尺尺度用地板校正，不靠 VIO 特徵點（靜止初始化時 VIO 的尺度不準）
  SIZE_M="${MAP_SIZE_M:-20}"
  CELLS="$(python -c "print(int(round($SIZE_M / 0.05)))")"
  HALF="$(python -c "print(-$SIZE_M / 2)")"
  start mapper.log python nav/live_mapper.py --ros-args -p use_sim_time:=false -p depth_topic:=/camera/depth_est \
    -p origin_xy:="[$HALF, $HALF]" -p size_xy:="[$CELLS, $CELLS]" -p depth_dump:="$OUT/nav_depth.npz"
  start slam_bag.log ros2 bag record -s mcap --storage-preset-profile zstd_fast -o "$OUT/slam_bag" \
    /slam/odom /map /tf /tf_static /ov_msckf/poseimu /ov_msckf/points_slam /camera/depth_est/status /ov_msckf/rotating_hint /ov_msckf/stationary_hint \
    "${FLOOR_TOPICS[@]}"
  RVIZ_CFG="$ROOT/nav/config/slam_demo.rviz"
fi
if [[ "${VIEW:-1}" == 1 ]]; then
  start rviz.log rviz2 -d "$RVIZ_CFG"
fi
echo "OpenVINS 啟動中：車子先靜止 2 秒讓它初始化。Ctrl+C 結束（只關這裡開的，錄影與自動駕駛不受影響）"
while true; do sleep 1; done
