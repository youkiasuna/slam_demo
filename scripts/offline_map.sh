#!/usr/bin/env bash
# 實車錄影離線建圖（074）：播錄影的一段（sim time）→ OpenVINS + slam_tf_bridge + 即時深度（地板校正）+ 柵格建圖（nav/live_mapper.py），
# 播完存地圖（nav2 map_saver）並畫一張疊上 VIO 軌跡的圖。一次只跑一組（OpenVINS 吃 CPU，同時跑會互相影響）。
# 用法（pixi 環境內）：
#   PLAY_START=<秒> PLAY_DURATION=<秒> [OV_SET="k=v ..."] [OV_HINTS=rot_still] [MANIFEST=<car.json>] \
#     bash scripts/offline_map.sh outputs/real/<run> <標籤>
# 輸出：<run>/offline_map/<標籤>/（map.pgm / map.yaml / map_traj.png、estimate.tum、各節點 log）
# MAP_SIZE_M（預設 20）、SLAM_DOMAIN_ID（預設 81）、PLAY_RATE（預設 1.0）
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

set_args=()
for kv in ${OV_SET:-}; do set_args+=(--set "$kv"); done
python tools/make_openvins_config.py --manifest "$MANIFEST" --out "$OUT/config" "${set_args[@]}" >/dev/null
echo "${OV_SET:-} hints=${OV_HINTS:-none} play=${PLAY_START:-0}+${PLAY_DURATION:-all} manifest=$MANIFEST" > "$OUT/overrides.txt"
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
start depth_node.log env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_WAIT_POLICY=PASSIVE \
  "$PIXI" run --manifest-path "$ROOT/pixi.toml" -e depth python depth/live_depth_node.py --ros-args -p use_sim_time:=true \
  -p student_ckpt:=outputs/distill/student_real/best.pt -p floor_manifest:="$MANIFEST"
SIZE_M="${MAP_SIZE_M:-20}"
CELLS="$(python -c "print(int(round($SIZE_M / 0.05)))")"
HALF="$(python -c "print(-$SIZE_M / 2)")"
start mapper.log python nav/live_mapper.py --ros-args -p use_sim_time:=true -p depth_topic:=/camera/depth_est \
  -p origin_xy:="[$HALF, $HALF]" -p size_xy:="[$CELLS, $CELLS]" -p depth_dump:="$OUT/nav_depth.npz"
start pose.log python tools/pose_logger.py --topic /ov_msckf/poseimu --type pose_cov --out "$OUT/estimate.tum" --stats "$OUT/pose_stats.json"
start base_pose.log python tools/pose_logger.py --topic /slam/odom --type odometry --out "$OUT/slam_base.tum" --stats "$OUT/base_stats.json"
if [[ -n "${OV_HINTS:-}" ]]; then
  start hints.log python tools/hint_replay.py "$RUN/bag" "$OV_HINTS"
fi
for _ in $(seq 1 60); do grep -q "就緒" "$OUT/depth_node.log" 2>/dev/null && break; sleep 1; done
sleep 3
dur_args=(); [[ -n "${PLAY_DURATION:-}" ]] && dur_args=(--playback-duration "$PLAY_DURATION")
ros2 bag play "$RUN/bag" --clock 200 --rate "${PLAY_RATE:-1.0}" --start-offset "${PLAY_START:-0}" "${dur_args[@]}" \
  --topics /camera/image_raw /camera/camera_info /imu/data >"$OUT/play.log" 2>&1
sleep 3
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
