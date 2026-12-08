#!/usr/bin/env bash
# 實車錄影離線建圖（074）：播錄影的一段（sim time）→ OpenVINS + slam_tf_bridge + 即時深度（地板校正）+ 柵格建圖（nav/live_mapper.py），
# 播完存地圖（nav2 map_saver）並畫一張疊上 VIO 軌跡的圖。一次只跑一組（OpenVINS 吃 CPU，同時跑會互相影響）。
# 用法（pixi 環境內）：
#   PLAY_START=<秒> PLAY_DURATION=<秒> [OV_SET="k=v ..."] [OV_HINTS=rot_still] [MANIFEST=<car.json>] \
#     bash scripts/offline_map.sh outputs/real/<run> <標籤>
# 輸出：<run>/offline_map/<標籤>/（map.pgm / map.yaml / map_traj.png、estimate.tum、各節點 log）
# MAP_SIZE_M（預設 20）、SLAM_DOMAIN_ID（預設 81）、PLAY_RATE（預設 1.0）
# MAP_MAX_RANGE（080，089 起預設 1.5，和 run_real.sh 相同；之前 4.0）：建圖用的深度最大距離（m，nav/live_mapper.py 的 max_range）
# FLOOR=1（080）：地板視覺里程 tools/floor_odom.py 當 OpenVINS 輪速計（use_wheel、配對 0.12 s），存 floor_odom.csv
# DEPTH（080）：da3（089 起預設，DA3 Metric Large）| student（outputs/distill/student_real/best.pt，089 前的預設）
# DEPTH_SCALE（089）：raw（預設，模型輸出的公尺深度直接用）| floor（地板逆深度校正，089 前的預設）| vio（VIO 特徵點校正比例）。
#   12-08 貼紙測距：地板校正遠處爆掉（DA3 2–3 m +145%），DA3 原始 ±15%
# FULL=1（080）：用 run_real.sh 完整模式的建圖（掃描比對 scan_match 2、只寫對準過的格子）+ nav/relocalizer.py（迴環修正 + 位姿圖），
#   播完前 CLOSE_BEFORE_S 秒（預設 25；080 是 15，但播放器啟動要幾秒，只剩約 5 s 畫面，081 沒回起點時的備援要 6 s）呼叫 /relocalizer/close_loop，播完等 8 s 讓地圖重建再存
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
RUN="$(cd "${1:?要給錄影資料夾}" && pwd)"
LABEL="${2:?要給標籤}"
MANIFEST="${MANIFEST:-$RUN/car/car.json}"
OUT="$RUN/offline_map/$LABEL"
rm -rf "$OUT"
mkdir -p "$OUT"
export ROS_DOMAIN_ID="${SLAM_DOMAIN_ID:-81}"
set +u
source "$ROOT/third_party/ws/install/setup.bash"
set -u

PIDS=()
cleanup() {
  for pid in "${PIDS[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
  sleep 2
  for pid in "${PIDS[@]}"; do kill -KILL -- "-$pid" 2>/dev/null || true; done
}
trap cleanup EXIT
start() { local log="$1"; shift; setsid "$@" >"$OUT/$log" 2>&1 & PIDS+=("$!"); }

FLOOR="${FLOOR:-0}"; FULL="${FULL:-0}"; MAX_RANGE="${MAP_MAX_RANGE:-1.5}"
set_args=()
[[ "$FLOOR" == 1 ]] && set_args+=(--set use_wheel=true --set wheel_window=0.12)
for kv in ${OV_SET:-}; do set_args+=(--set "$kv"); done
python tools/make_openvins_config.py --manifest "$MANIFEST" --out "$OUT/config" "${set_args[@]}" >/dev/null
echo "${OV_SET:-} hints=${OV_HINTS:-none} play=${PLAY_START:-0}+${PLAY_DURATION:-all} manifest=$MANIFEST floor=$FLOOR full=$FULL max_range=$MAX_RANGE depth=${DEPTH:-da3} scale=${DEPTH_SCALE:-raw} ckpt=${DEPTH_CKPT:-}" > "$OUT/overrides.txt"
export OV_BIAS_FILE="$OUT/config/bias.txt"
jget() { python -c "import json,sys; m=json.load(open('$MANIFEST')); v=eval(sys.argv[1], {}, {'m': m}); print(*v) if isinstance(v, list) else print(v)" "$1"; }

start rsp.log ros2 run robot_state_publisher robot_state_publisher --ros-args -p use_sim_time:=true \
  -p robot_description:="$(< "$RUN/car/car.urdf")"
start openvins.log ros2 run ov_msckf run_subscribe_msckf --ros-args -r __ns:=/ov_msckf \
  -p use_sim_time:=true -p verbosity:=WARNING -p use_stereo:=false -p max_cameras:=1 \
  -p publish_global_to_imu_tf:=false -p publish_calibration_tf:=false -p config_path:="$OUT/config/estimator_config.yaml"
start tf_bridge.log python nav/slam_tf_bridge.py --ros-args -p use_sim_time:=true \
  -p imu_xyz_in_base:="[$(jget "m['imu']['xyz_in_base']" | tr ' ' ',')]" -p start_xy_yaw:="[0.0, 0.0, 0.0]" \
  -p base_height_m:="$(jget "m['base_height']")"
PIXI="$(command -v pixi || echo "$HOME/.pixi/bin/pixi")"
case "${DEPTH_SCALE:-raw}" in
  floor) SCALE_ARGS=(-p floor_manifest:="$MANIFEST") ;;
  raw)   SCALE_ARGS=(-p rescale:=false) ;;
  vio)   SCALE_ARGS=(-p rescale:=true) ;;
  *) echo "DEPTH_SCALE 要是 floor / raw / vio" >&2; exit 2 ;;
esac
DEPTH_ARGS=(-p student_ckpt:="${DEPTH_CKPT:-outputs/distill/student_real/best.pt}"); [[ "${DEPTH:-da3}" == da3 ]] && DEPTH_ARGS=(-p "student_ckpt:=''")   # 空值要寫成 ''，-p student_ckpt:= 會讓 rcl 解析失敗（089 前 DEPTH=da3 不能用）
start depth_node.log env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_WAIT_POLICY=PASSIVE \
  "$PIXI" run --manifest-path "$ROOT/pixi.toml" -e depth python depth/live_depth_node.py --ros-args -p use_sim_time:=true \
  "${DEPTH_ARGS[@]}" "${SCALE_ARGS[@]}"
SIZE_M="${MAP_SIZE_M:-20}"
CELLS="$(python -c "print(int(round($SIZE_M / 0.05)))")"
HALF="$(python -c "print(-$SIZE_M / 2)")"
MAPPER_ARGS=(-p max_range:="$MAX_RANGE")
[[ "$FULL" == 1 ]] && MAPPER_ARGS+=(-p freeze_mode:=known -p scan_match:=2 -p map_write:=registered_verified -p scan_nav_layer:=true
                                    -p lap_dump:="$OUT/lap_records.npz")
start mapper.log python nav/live_mapper.py --ros-args -p use_sim_time:=true -p depth_topic:=/camera/depth_est \
  -p origin_xy:="[$HALF, $HALF]" -p size_xy:="[$CELLS, $CELLS]" -p depth_dump:="$OUT/nav_depth.npz" "${MAPPER_ARGS[@]}"
if [[ "$FULL" == 1 ]]; then
  start reloc.log env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_WAIT_POLICY=PASSIVE \
    "$PIXI" run --manifest-path "$ROOT/pixi.toml" -e depth python nav/relocalizer.py --ros-args -p use_sim_time:=true \
    -p depth_topic:=/camera/depth_est -p scan_anchor:=2 -p keyframe_dump:="$OUT/lap_keyframes.pkl" -p loop_posegraph:=true
fi
if [[ "$FLOOR" == 1 ]]; then
  start floor_odom.log python tools/floor_odom.py --ros-args -p use_sim_time:=true -p manifest:="$MANIFEST" -p csv:="$OUT/floor_odom.csv"
fi
start pose.log python tools/pose_logger.py --topic /ov_msckf/poseimu --type pose_cov --out "$OUT/estimate.tum" --stats "$OUT/pose_stats.json"
start base_pose.log python tools/pose_logger.py --topic /slam/odom --type odometry --out "$OUT/slam_base.tum" --stats "$OUT/base_stats.json"
if [[ -n "${OV_HINTS:-}" ]]; then
  start hints.log python tools/hint_replay.py "$RUN/bag" "$OV_HINTS"
fi
for _ in $(seq 1 60); do grep -q "就緒" "$OUT/depth_node.log" 2>/dev/null && break; sleep 1; done
sleep 3
dur_args=(); [[ -n "${PLAY_DURATION:-}" ]] && dur_args=(--playback-duration "$PLAY_DURATION")
ros2 bag play "$RUN/bag" --clock 200 --rate "${PLAY_RATE:-1.0}" --start-offset "${PLAY_START:-0}" "${dur_args[@]}" \
  --topics /camera/image_raw /camera/camera_info /imu/data >"$OUT/play.log" 2>&1 &
PLAY_PID=$!
if [[ "$FULL" == 1 && -n "${PLAY_DURATION:-}" ]]; then
  CLOSE_AT="$(python -c "print(max(0.0, ${PLAY_DURATION} / ${PLAY_RATE:-1.0} - ${CLOSE_BEFORE_S:-25}))")"
  ( sleep "$CLOSE_AT"; timeout 30 ros2 service call /relocalizer/close_loop std_srvs/srv/Trigger >"$OUT/close_loop.log" 2>&1 ) &
fi
wait "$PLAY_PID"
sleep 3
if [[ "$FULL" == 1 ]]; then
  # 有發布迴環修正時等 live_mapper 重建完（12-02 第 3 輪 2318 張 082 之前 31 s、之後 7 s，固定等 8 s 時存到的是重建前的地圖，081）；
  # 播完 8 s 還沒有迴環修正就不等
  for i in $(seq 1 120); do
    grep -q "重建地圖" "$OUT/mapper.log" 2>/dev/null && { sleep 2; break; }
    if ! grep -q -E "迴環修正完成|沒有回到起點，只用途中的迴環" "$OUT/reloc.log" 2>/dev/null && (( i >= 8 )); then break; fi
    sleep 1
  done
fi
timeout 40 ros2 run nav2_map_server map_saver_cli -f "$OUT/map" --ros-args -p save_map_timeout:=20.0 -p use_sim_time:=true \
  >"$OUT/map_saver.log" 2>&1 || echo "存地圖失敗，看 $OUT/map_saver.log" >&2
python - "$OUT" <<'EOF'
"""map.pgm + VIO 軌跡（/slam/odom 的 base_link，map 座標）→ map_traj.png"""
import sys
from pathlib import Path
import cv2, numpy as np, yaml
out = Path(sys.argv[1])
if not (out / "map.yaml").exists():
    sys.exit(0)
meta = yaml.safe_load((out / "map.yaml").read_text())
img = cv2.imread(str(out / meta["image"]), cv2.IMREAD_GRAYSCALE)
res, (ox, oy) = meta["resolution"], meta["origin"][:2]
vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
tum = out / "slam_base.tum"
if tum.exists() and tum.stat().st_size > 0:
    p = np.loadtxt(tum, ndmin=2)[:, 1:3]
    px = ((p[:, 0] - ox) / res).astype(int); py = (img.shape[0] - 1 - (p[:, 1] - oy) / res).astype(int)
    for a, b in zip(zip(px[:-1], py[:-1]), zip(px[1:], py[1:])):
        cv2.line(vis, a, b, (0, 0, 255), 1)
    cv2.circle(vis, (px[0], py[0]), 4, (0, 200, 0), -1)
occ = np.where(img < 100)
if len(occ[0]):
    y0, y1, x0, x1 = max(occ[0].min() - 40, 0), occ[0].max() + 40, max(occ[1].min() - 40, 0), occ[1].max() + 40
    vis = vis[y0:y1, x0:x1]
cv2.imwrite(str(out / "map_traj.png"), cv2.resize(vis, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
EOF
python tools/eval_real_vio.py --est "$OUT/estimate.tum" --run "$RUN" --out "$OUT/real_eval.json" || true
echo "輸出：$OUT"
