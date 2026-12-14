#!/usr/bin/env bash
# 階段 4 閉環測試：Gazebo → OpenVINS（即時）→ TF 橋接 → 即時建圖 → 建圖圈 → Nav2 導航到多個目標 → 評估。
# 在 pixi 環境內執行：pixi run nav-sim
# 環境變數：SEED GOALS（目標 JSON）DEPTH_TOPIC RELOC（1 開啟重新定位）EXCITE（1 導航時注入速度激勵）GUARD（1 VIO 失效偵測與恢復）LOOP（1 建圖圈結束時迴環修正）TEST_FAULT_S（導航開始幾秒後強制觸發一次失效，測試用）TEST_MAP_FAULT_S（同上，建圖圈開始後幾秒；088 起不受起步寬限期限制）TEST_FAULT_NEAR_M（導航中離障礙物小於這個距離 m 時強制失效一次，104）BACKOFF_CLEAR_M（重新錨定後離障礙物小於這個距離就先移開，預設同 scan_clearance_m 0.32，104）ALLOW_UNKNOWN（1 規劃可穿過未知區）WARMUP（1：建圖圈前先暖機）INFLATION（膨脹半徑 m）COST_SCALING（膨脹成本衰減）RELOC_GPU（1：重新定位的特徵比對用 GPU）CLOCK_HZ（/clock 降頻，0 不降）FREEZE_MAP（預設 2：只鎖建圖圈已知的格子；1：建圖圈後全部凍結；0：不凍結）CORNER_SPIN（1：建圖圈在中間三個角原地轉一圈）SCAN_MATCH（1：深度和建圖圈地圖比對、只記錄；2：發布修正、用深度確認錨點）EXPLORE（1：建圖圈後探索房間內部、原地轉補死角；EXPLORE_VIEW_CLEAR 視點離障礙物 m，預設 explore.py 的 0.5）LAP_SCAN（1：建圖圈中深度和幾秒前的地圖比對、邊建圖邊修正，需 SCAN_MATCH=2）LOOP_PG（1：迴環修正用位姿圖優化，需 LOOP=1）SCAN_PARTIAL（1：掃描比對只有一個軸退化時只修可觀的分量，需 SCAN_MATCH=2）GLOBAL_PADDING（全域 costmap 車身外擴 m，比 inscribed 0.16 + 外擴 還窄的縫不規劃）INTERACTIVE（1：建圖後在 Gazebo 地面拉箭頭或用 RViz 2D Goal Pose 指定目標位置與朝向，INTERACTIVE_S 秒或 Ctrl+C 結束；GOAL_YAW_TOL 到點朝向容許 rad，預設 0.15）VIEW（1：在主機桌面開 Gazebo 與 RViz）CONTROLLER（rpp 或 mppi）STATIC_LAYER（0：全域 costmap 不用靜態地圖）DEPTH_DUMP_S（凍結後存離線分析深度的間隔秒，預設 2）MAP_WRITE（導航中寫地圖：verified、registered 比對通過才用修正後位姿寫、registered_orb 再加最近有小修正時、registered_verified 再加位姿確認過時；SCAN_MATCH=2 時預設 registered_verified）SCAN_NAV_LAYER（1：掃描比對也用導航中對準過的格子；SCAN_MATCH=2 時預設 1）STEREO_BASELINE（m，> 0 時 OpenVINS 用雙目，057）WHEEL（1：加模擬輪速編碼器，WHEEL_CPR、WHEEL_WINDOW，058）DEGRADE（phone：相機影像先變成像手機拍的，可加覆蓋如 "phone jpeg=0"，063）OV_SET（OpenVINS 設定覆蓋，空白分隔的 key=value，如 'histogram_method="NONE"'，067）SCAN_DOUBT（多視角錨點深度存疑門檻 m，0.0 關閉，087）FALLBACK_VIEWS（0：建圖圈接續不改用單張錨點，088）REAL_RUN REAL_MAP（實際場地：實車輸出資料夾與地圖包的 map.npz，110；MOTOR_GAIN、REAL_DRIVE_SPEED）DEPTH_EDGES（1：迴環位姿圖加相近關鍵幀深度 PnP 的公制位移邊，需 LOOP_PG=1，121）STARTUP_GAP_M（建圖圈起步 VIO 位移和指令積分差的失效門檻 m；預設 0.5，實際場地 99 = 停用，同 run_real，119）RUN_NAME FORCE_GPU
#
# 真值的用途只有兩個：建圖圈用它開車（代替實際上人工遙控繞場）、事後評估。
# SLAM、建圖、Nav2 都只看相機與 IMU。
set -euo pipefail
export ROS_DOMAIN_ID="${NAV_DOMAIN_ID:-66}"
export GZ_PARTITION="${GZ_PARTITION:-slam_demo_$ROS_DOMAIN_ID}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
SEED="${SEED:-42}"
GOALS="${GOALS:-$ROOT/nav/config/goals_loop.json}"
DEPTH_TOPIC="${DEPTH_TOPIC:-/sim/depth}"
# 目標檔記的場景種子（tools/interior_goals.py 的 "seed"）要和這次的 SEED 一樣。057–084 的批次腳本沒傳 SEED，
# 每一輪都在 seed 42 的場景跑別的種子選的目標，有的離障礙物只有 0.08 m（更新紀錄 085）
goals_seed=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get("seed", ""))' "$GOALS" 2>/dev/null || true)
if [[ -n "$goals_seed" && "$goals_seed" != "$SEED" ]]; then
  echo "目標檔 $GOALS 是 seed $goals_seed 的場景選的，這次 SEED=$SEED，停止" >&2
  exit 4
fi
RUN="$ROOT/outputs/nav/${RUN_NAME:-seed${SEED}}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN"
echo "輸出目錄：$RUN"

busy=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null \
  | awk -F', ' '$2 > 1024 {print $1}' || true)
if [[ -n "$busy" && "${FORCE_GPU:-0}" != "1" ]]; then
  echo "GPU 正被其他程式使用（PID: $busy），停止。確定要跑請設 FORCE_GPU=1" >&2
  exit 3
fi

# 非互動式 bash 放到背景的程式會忽略 SIGINT，一律用 SIGTERM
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
# ros2 service call 偶爾一直等不到服務回應（b39_s77：迴環修正後呼叫 /relocalizer/localize，relocalizer 沒收到請求，
# 卡 37 分鐘到整次逾時）：每次最多等 30 s，重試 3 次
srv_call() {
  local i
  for i in 1 2 3; do
    timeout -k 5 30 ros2 service call "$@" && return 0
    echo "服務呼叫 $1 沒有回應（第 $i 次）" >&2
  done
  return 1
}

set +u
source "$ROOT/third_party/ws/install/setup.bash"
set -u

# --- 場景與模擬 -------------------------------------------------------------
# 互動模式（INTERACTIVE=1，更新紀錄 051、053）：建圖後不跑目標檔，在 Gazebo 地面上拉箭頭（目標箭頭外掛）或用 RViz 的
# 2D Goal Pose 指定目標位置與朝向；view_sim.sh 看 INTERACTIVE 決定要不要載入外掛、改 RViz 的目標話題
export INTERACTIVE="${INTERACTIVE:-0}"
# 導航中的柵格圖（更新紀錄 055）：SCAN_MATCH=2 時預設「比對對準過的用修正後位姿寫、確認過的用估計位姿寫」，
# 掃描比對也用只收對準過的導航層（b59：0.2 m 內 22 → 25/28、誤差 90% 0.25 → 0.17 m，障礙物內畫成 free 474 → 190）
if [[ "${SCAN_MATCH:-0}" == 2 ]]; then
  MAP_WRITE="${MAP_WRITE:-registered_verified}"; SCAN_NAV_LAYER="${SCAN_NAV_LAYER:-1}"
else
  MAP_WRITE="${MAP_WRITE:-verified}"; SCAN_NAV_LAYER="${SCAN_NAV_LAYER:-0}"
fi
MARKER_ARG=(); [[ "$INTERACTIVE" == 1 ]] && MARKER_ARG=(--goal-marker)
# 地圖包（099）：MAP_SAVE=<目錄> 建圖圈後存關鍵幀與地圖；MAP_LOAD=<目錄> 不跑建圖圈，載入後開機定位再導航。
# SPAWN_XY_YAW="x y yaw" 只移動車子出生位置（障礙物照預設出生點擺，同一個場景）
SPAWN_ARG=(); [[ -n "${SPAWN_XY_YAW:-}" ]] && read -r -a _sp <<< "$SPAWN_XY_YAW" && SPAWN_ARG=(--spawn-xy-yaw "${_sp[@]}")
MAP_SAVE="${MAP_SAVE:-}"; MAP_LOAD="${MAP_LOAD:-}"
[[ -n "$MAP_SAVE" ]] && mkdir -p "$MAP_SAVE"
if [[ -n "$MAP_LOAD" ]]; then for f in keyframes.pkl map.npz; do [[ -f "$MAP_LOAD/$f" ]] || { echo "地圖包缺 $MAP_LOAD/$f" >&2; exit 1; }; done; fi
# 雙目（STEREO_BASELINE，m，> 0 時開；更新紀錄 056、057）：場景多一支右相機，OpenVINS 用雙目、外參固定不線上校正
# （056：開著時右相機外參漂、基線變自由變數，比單目還差）。重新定位、建圖照舊只用左相機
STEREO_BASELINE="${STEREO_BASELINE:-0}"
STEREO=0; python -c "import sys; sys.exit(0 if float(sys.argv[1]) > 0 else 1)" "$STEREO_BASELINE" && STEREO=1
[[ "$STEREO" == 1 ]] && MARKER_ARG+=(--stereo-baseline "$STEREO_BASELINE")
# 實際場地（110）：REAL_RUN=<實車輸出資料夾> REAL_MAP=<實車 map.npz>：障礙物、建圖圈路線、車子尺寸、馬達比例（MOTOR_GAIN="直線 原地轉"）照實車
REAL_ARG=()
if [[ -n "${REAL_RUN:-}" ]]; then
  REAL_ARG=(--real-run "$REAL_RUN" --real-map "${REAL_MAP:?REAL_RUN 要配 REAL_MAP}" --motor-gain ${MOTOR_GAIN:-1.2 2.1})
fi
if [[ "$DEPTH_TOPIC" == "/sim/depth" ]]; then
  python sim/generate_world.py --seed "$SEED" --output "$RUN/world" --depth-rate 5 "${MARKER_ARG[@]}" "${SPAWN_ARG[@]}" "${REAL_ARG[@]}"
else
  # 純相機：不產生真值深度相機，省下 Gazebo 算圖與橋接的 CPU
  python sim/generate_world.py --seed "$SEED" --output "$RUN/world" --no-depth "${MARKER_ARG[@]}" "${SPAWN_ARG[@]}" "${REAL_ARG[@]}"
fi
# 實際場地的地圖比 9 m 大、車子是實車的 footprint；建圖圈照實車的速度（31.8 m / 254 s，平均 0.125 m/s）
MAP_ARGS=(); DRIVE_SPEED=(0.05 0.32 3.0)
if [[ -n "${REAL_RUN:-}" ]]; then
  read -r MAP_OX MAP_N < <(python -c "import json;m=json.load(open('$RUN/world.json'))['map'];print(m['origin_xy'][0], m['size_xy'][0])")
  MAP_ARGS=(-p "origin_xy:=[$MAP_OX, $MAP_OX]" -p "size_xy:=[$MAP_N, $MAP_N]")
  DRIVE_SPEED=(${REAL_DRIVE_SPEED:-0.08 0.18 8.0})
fi
start gazebo.log gz sim -r -s --headless-rendering "$RUN/world.sdf" -v 2
# /clock 降頻（CLOCK_HZ，預設 100；0 = 不降頻）：Gazebo 每個物理步（2.5 ms）發一次 /clock，每個 use_sim_time 的
# Python 節點都要逐則處理，一個約 20% CPU（7 個約 1.4 核）。改由 C++ 的 topic_tools throttle 轉發（更新紀錄 025）
CLOCK_HZ="${CLOCK_HZ:-100}"
BRIDGE_CFG="$ROOT/sim/config/bridge.yaml"
if [[ "$CLOCK_HZ" != 0 ]]; then
  sed 's|^- ros_topic_name: /clock$|- ros_topic_name: /clock_raw|' "$BRIDGE_CFG" > "$RUN/bridge.yaml"
  grep -q "ros_topic_name: /clock_raw" "$RUN/bridge.yaml" || { echo "bridge.yaml 找不到 /clock" >&2; exit 1; }
  BRIDGE_CFG="$RUN/bridge.yaml"
  start clock.log ros2 run topic_tools throttle messages /clock_raw "$CLOCK_HZ" /clock
fi
if [[ "$INTERACTIVE" == 1 ]]; then
  # Gazebo 畫面拉的目標箭頭（sim/gui_plugins/goal_arrow 發布的 gz.msgs.Pose）→ /sim/goal_arrow（只給 nav/goal_marker.py，不可接進定位）
  [[ "$BRIDGE_CFG" == "$RUN/bridge.yaml" ]] || cp "$BRIDGE_CFG" "$RUN/bridge.yaml"
  BRIDGE_CFG="$RUN/bridge.yaml"
  cat >> "$BRIDGE_CFG" <<'YAML'

- ros_topic_name: /sim/goal_arrow
  gz_topic_name: /sim/goal_arrow
  ros_type_name: geometry_msgs/msg/PoseStamped
  gz_type_name: gz.msgs.Pose
  direction: GZ_TO_ROS
YAML
fi
# 手機相機劣化（DEGRADE=phone，更新紀錄 063）：Gazebo 相機改發 *_clean，tools/camera_degrade.py（捲簾快門、動態模糊、雜訊、JPEG、
# 時間延遲，061）變成手機影像後發布原本的話題，OpenVINS、重新定位拿到的都是劣化後的影像
RELOC_EXTRA=()
if [[ -n "${DEGRADE:-}" ]]; then
  [[ "$BRIDGE_CFG" == "$RUN/bridge.yaml" ]] || cp "$BRIDGE_CFG" "$RUN/bridge.yaml"
  BRIDGE_CFG="$RUN/bridge.yaml"
  sed -i 's|^- ros_topic_name: /camera/image_raw$|- ros_topic_name: /camera/image_clean|; s|^- ros_topic_name: /camera_right/image_raw$|- ros_topic_name: /camera_right/image_clean|' "$BRIDGE_CFG"
  grep -q "ros_topic_name: /camera/image_clean" "$BRIDGE_CFG" || { echo "bridge.yaml 找不到 /camera/image_raw" >&2; exit 1; }
  degrade_args=(-p fx:="$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["camera"]["fx"])' "$RUN/world.json")")
  degrade_args+=(-p "spec:=$DEGRADE")   # 整串交給節點解析（067：同一個鍵給兩次 -p 時第二次可能不生效）
  start camera_degrade.log python tools/camera_degrade.py --ros-args -p use_sim_time:=true "${degrade_args[@]}"
  RELOC_EXTRA=(-p image_wait_s:=0.5)   # 影像比深度晚到 20–50 ms，重新定位要等（不然每一張深度都配不到影像）
fi
# 深度「無法判斷」且建議修正 ≥ SCAN_DOUBT m 的多視角錨點先不接受（relocalizer scan_doubt_m，預設 0.35，087）。
# 浮點數要寫 0.0（ROS 參數型別要和宣告一致，寫 0 會變整數）
[[ -n "${SCAN_DOUBT:-}" ]] && RELOC_EXTRA+=(-p scan_doubt_m:="$SCAN_DOUBT")
# 建圖圈恢復要接續時，有一致的 ORB 單張錨點就用它（relocalizer fallback_views，預設 1；0 照舊用失效前的位姿，088）
[[ -n "${FALLBACK_VIEWS:-}" ]] && RELOC_EXTRA+=(-p fallback_views:="$FALLBACK_VIEWS")
[[ "${DEPTH_EDGES:-0}" == 1 ]] && RELOC_EXTRA+=(-p loop_depth_edges:=true)   # 121：位姿圖加相近關鍵幀深度 PnP 位移邊
[[ -n "$MAP_SAVE" ]] && RELOC_EXTRA+=(-p map_save:="$MAP_SAVE/keyframes.pkl")
[[ -n "$MAP_LOAD" ]] && RELOC_EXTRA+=(-p map_load:="$MAP_LOAD/keyframes.pkl")
start bridge.log ros2 run ros_gz_bridge parameter_bridge --ros-args -p config_file:="$BRIDGE_CFG"
if [[ "${VIEW:-0}" == 1 ]]; then
  # 在主機桌面（DISPLAY，預設 :0）開 Gazebo 畫面與 RViz，看得到建圖圈；關掉視窗不影響模擬
  start view.log bash "$ROOT/scripts/view_sim.sh"
fi
start rsp.log ros2 run robot_state_publisher robot_state_publisher --ros-args \
  -p use_sim_time:=true -p robot_description:="$(< "$RUN/world.urdf")"
CHECK_ARGS=(); OV_ARGS=(); OV_CAMS=(false 1)
[[ "$STEREO" == 1 ]] && { CHECK_ARGS=(--stereo); OV_ARGS=(--stereo --set calib_cam_extrinsics=false); OV_CAMS=(true 2); }
python tools/check_topics.py --timeout 90 "${CHECK_ARGS[@]}" | tee "$RUN/topic_check.json"
# 輪速編碼器（WHEEL=1，更新紀錄 058；實車目前沒有，只給比較實驗）：Gazebo 後輪角度 → 模擬編碼器 → OpenVINS 車身速度量測
if [[ "${WHEEL:-0}" == 1 ]]; then
  OV_ARGS+=(--set use_wheel=true)
  start wheel_encoder.log python tools/wheel_encoder.py --ros-args -p use_sim_time:=true \
    -p counts_per_rev:="${WHEEL_CPR:-1320}" -p window_s:="${WHEEL_WINDOW:-0.1}"
fi

# --- SLAM、TF、建圖 ---------------------------------------------------------
for kv in ${OV_SET:-}; do OV_ARGS+=(--set "$kv"); done   # 和 run_openvins.sh 的 OV_SET 相同（067：比較 histogram_method）
python tools/make_openvins_config.py --manifest "$RUN/world.json" --out "$RUN/openvins" "${OV_ARGS[@]}" >/dev/null
# 用迴圈包住 OpenVINS：vio_guard 判定失效時會結束它，這裡自動重啟（車子靜止時由 ZUPT 初始化）
# OpenVINS 每秒寫 IMU bias；vio_guard 重啟 OpenVINS 後的靜止初始化沿用（patches/open_vins_bias_prior.patch）
export OV_BIAS_FILE="$RUN/openvins/bias.txt"
# 不發布 OpenVINS 自己的 TF（global → imu、imu → cam0）：IMU 頻率各約 160 Hz，佔 /tf 的 88%，有 TF 監聽器的節點
# （relocalizer、live_mapper 是 Python）都要逐則處理，卻沒有節點用到（TF 樹由 slam_tf_bridge 發布）；重啟後還沒收到 /clock 時
# 時間戳是 0，每次重啟都讓 Nav2 各節點印 TF_OLD_DATA 警告（更新紀錄 030）
start openvins.log bash -c 'while true; do
  ros2 run ov_msckf run_subscribe_msckf --ros-args -r __ns:=/ov_msckf \
    -p use_sim_time:=true -p verbosity:="${OV_VERBOSITY:-WARNING}" -p use_stereo:="$1" -p max_cameras:="$2" \
    -p publish_global_to_imu_tf:=false -p publish_calibration_tf:=false \
    -p config_path:="$0"
  echo "OpenVINS 結束，1 秒後重啟"; sleep 1
done' "$RUN/openvins/estimator_config.yaml" "${OV_CAMS[@]}"
read -r sx sy syaw < <(python -c "import json;m=json.load(open('$RUN/world.json'));print(*m['start_xy_yaw'])")
read -r ix iy iz < <(python -c "import json;m=json.load(open('$RUN/world.json'));print(*m['imu']['xyz_in_base'])")
start tf_bridge.log python nav/slam_tf_bridge.py --ros-args -p use_sim_time:=true \
  -p imu_xyz_in_base:="[$ix, $iy, $iz]" -p start_xy_yaw:="[$sx, $sy, $syaw]"
if [[ "$DEPTH_TOPIC" == "/camera/depth_est" ]]; then
  # 純相機：即時單目深度（DA3 + VIO 尺度校正，GPU），取代 Gazebo 真值深度
  PIXI="$(command -v pixi || echo "$HOME/.pixi/bin/pixi")"
  start depth_node.log env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_WAIT_POLICY=PASSIVE \
    "$PIXI" run --manifest-path "$ROOT/pixi.toml" -e depth python depth/live_depth_node.py \
    --ros-args -p use_sim_time:=true
fi
# 預設 2（更新紀錄 044）：b35–b37 三批 93/96、0.2 m 內 66/96、接觸 1 筆；0 會讓偏掉的定位擦掉建圖圈畫對的障礙物（041）
FREEZE_MAP="${FREEZE_MAP:-2}"
FREEZE_MODE=all; [[ "$FREEZE_MAP" == 2 ]] && FREEZE_MODE=known
start mapper.log python nav/live_mapper.py --ros-args -p use_sim_time:=true -p depth_topic:="$DEPTH_TOPIC" -p freeze_mode:=$FREEZE_MODE "${MAP_ARGS[@]}" \
  -p scan_match:="${SCAN_MATCH:-0}" -p scan_lap:="$([[ "${LAP_SCAN:-0}" == 1 ]] && echo true || echo false)" -p scan_match_partial:="$([[ "${SCAN_PARTIAL:-0}" == 1 ]] && echo true || echo false)" -p depth_dump:="$RUN/nav_depth.npz" -p depth_dump_period_s:="${DEPTH_DUMP_S:-2.0}" -p map_write:="$MAP_WRITE" -p scan_nav_layer:="$([[ "$SCAN_NAV_LAYER" == 1 ]] && echo true || echo false)" -p lap_dump:="$RUN/lap_records.npz" \
  ${MAP_SAVE:+-p map_save:="$MAP_SAVE/map.npz"} ${MAP_LOAD:+-p map_load:="$MAP_LOAD/map.npz"}
RELOC="${RELOC:-1}"   # 1：建圖圈存關鍵幀、導航時對建圖圈重新定位
# 1：relocalizer 在 pixi 的 depth 環境跑（有 PyTorch），ORB 暴力比對用 GPU。CPU 版在 VIO 恢復期間每次全域比對
# 685 ms、佔 4–6 核，GPU 版 22 ms（更新紀錄 025）
RELOC_GPU="${RELOC_GPU:-1}"
if [[ "$RELOC" == 1 && "$RELOC_GPU" == 1 ]]; then
  # OMP_WAIT_POLICY=PASSIVE：depth 環境的 OpenCV 用 OpenMP，工作執行緒做完每個平行區段後預設會空轉等待，
  # relocalizer 每秒 5 次 cvtColor + 1 次 ORB 就讓它佔掉約 50–67% CPU（更新紀錄 030）
  PIXI="$(command -v pixi || echo "$HOME/.pixi/bin/pixi")"
  start reloc.log env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_WAIT_POLICY=PASSIVE \
    "$PIXI" run --manifest-path "$ROOT/pixi.toml" -e depth python nav/relocalizer.py \
    --ros-args -p use_sim_time:=true -p depth_topic:="$DEPTH_TOPIC" -p scan_anchor:="${SCAN_MATCH:-0}" -p keyframe_dump:="$RUN/lap_keyframes.pkl" -p loop_posegraph:="$([[ "${LOOP_PG:-0}" == 1 ]] && echo true || echo false)" "${RELOC_EXTRA[@]}"
elif [[ "$RELOC" == 1 ]]; then
  start reloc.log python nav/relocalizer.py --ros-args -p use_sim_time:=true -p depth_topic:="$DEPTH_TOPIC" -p gpu_match:=false \
    -p scan_anchor:="${SCAN_MATCH:-0}" -p keyframe_dump:="$RUN/lap_keyframes.pkl" -p loop_posegraph:="$([[ "${LOOP_PG:-0}" == 1 ]] && echo true || echo false)" "${RELOC_EXTRA[@]}"
fi
start pose_logger.log python tools/pose_logger.py --topic /slam/odom --type odometry \
  --out "$RUN/slam_base.tum" --stats "$RUN/pose_logger.json"
start record.log ros2 bag record --use-sim-time -s mcap --storage-preset-profile zstd_fast -o "$RUN/bag" \
  /clock /sim/truth_odom /slam/odom /cmd_vel /cmd_vel_nav /collision_monitor_state /map /tf_static /reloc/correction /reloc/anchor /vio_guard/state /camera/depth_est/status \
  /local_costmap/costmap /global_costmap/costmap /plan /imu/data   # 卡住時要看 costmap 與路線（021）；IMU 比例（026）

GUARD="${GUARD:-1}"   # 1：VIO 健康監測與失效恢復（建圖圈：駕駛 → vio_guard；導航：collision monitor → vio_guard → /cmd_vel）
DRIVE_CMD=/cmd_vel
if [[ "$GUARD" == 1 ]]; then
  # 建圖圈就開始監測：建圖圈中失效時停車、重啟 OpenVINS、回滾地圖與關鍵幀、對已建的關鍵幀重新錨定（更新紀錄 017）
  start vio_guard.log python nav/vio_guard.py --ros-args -p use_sim_time:=true \
    -p openvins_match:="config_path:=$RUN/openvins/estimator_config.yaml" \
    -p test_fault_after_nav_s:="${TEST_FAULT_S:--1.0}" -p test_fault_near_m:="${TEST_FAULT_NEAR_M:--1.0}" ${BACKOFF_CLEAR_M:+-p anchor_backoff_clear_m:="$BACKOFF_CLEAR_M"} -p test_fault_after_start_s:="${TEST_MAP_FAULT_S:--1.0}" \
    -p start_unanchored:="$([[ -n "$MAP_LOAD" ]] && echo true || echo false)" \
    -p startup_gap_m:="${STARTUP_GAP_M:-$([[ -n "${REAL_RUN:-}" ]] && echo 99.0 || echo 0.5)}"
  DRIVE_CMD=/cmd_vel_safe
fi

if [[ -z "$MAP_LOAD" ]]; then
# --- 暖機（WARMUP=1，需要 RELOC=1）--------------------------------------------
# 第一段 VIO 的加速度計 bias 從 0 開始（靜止初始化看不到水平 bias），建圖圈前段漂移大、迴環修正依距離比例分配也修不好
# （23 次中 3 次 > 0.6 m，b11_gt4 1.39 m）。先在出發角繞一個小三角形讓 VIO 估出 bias，對起點關鍵幀做迴環修正，
# 再清空地圖與關鍵幀（保留起點）開始正式的建圖圈（更新紀錄 023）
wait_loop_closed() {   # 參數：輸出檔、要忽略的舊訊息（/reloc/loop_closed 是 latched）
  python - "$1" "${2:-}" <<'PYEOF'
import json, sys, time
from pathlib import Path
import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
rclpy.init()
node = rclpy.create_node("loop_wait")
old = sys.argv[2]
got = {}
latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
def on_msg(m):
    if m.data != old:
        got.setdefault("msg", m.data)
node.create_subscription(String, "/reloc/loop_closed", on_msg, latched)
end = time.monotonic() + 20
while "msg" not in got and time.monotonic() < end:
    rclpy.spin_once(node, timeout_sec=0.2)
result = json.loads(got["msg"]) if "msg" in got else {"closed": False}
Path(sys.argv[1]).write_text(json.dumps(result, indent=2) + "\n")
print("迴環修正：", result)
time.sleep(1.0 if "msg" in got else 0.0)   # 讓 live_mapper 開始重建
PYEOF
}
WARMUP_MSG=""
if [[ "${WARMUP:-0}" == 1 && "$RELOC" == 1 ]]; then
  echo "暖機開始：$(date +%T)"
  python sim/collect_driver.py --manifest "$RUN/world.json" --laps 1 --style smooth --speed 0.05 0.32 3.0 --warmup \
    --summary "$RUN/warmup_drive.json" --cmd-topic "$DRIVE_CMD" --face-start &
  wait $!
  srv_call /relocalizer/close_loop std_srvs/srv/Trigger | tail -1
  wait_loop_closed "$RUN/warmup_loop_closure.json"
  WARMUP_MSG=$(python -c "import json,sys; d=json.load(open(sys.argv[1])); print(json.dumps(d) if 'center' in d else '')" "$RUN/warmup_loop_closure.json")
  srv_call /relocalizer/restart_mapping std_srvs/srv/Trigger | tail -1
  srv_call /live_mapper/clear std_srvs/srv/Trigger | tail -1
fi

# --- 建圖圈 -----------------------------------------------------------------
echo "建圖圈開始：$(date +%T)"
# 迴環修正時，繞完原地轉回出發朝向（實際操作：建圖圈結束時回到出發點、朝出發時的方向）
FACE=(); [[ "${LOOP:-0}" == 1 ]] && FACE=(--face-start)
[[ "${CORNER_SPIN:-0}" == 1 ]] && FACE+=(--corner-spin)   # 補沿牆往回看的關鍵幀（更新紀錄 045）
# 放背景再 wait：前景指令執行中 bash 不處理 SIGTERM，建圖圈卡住時（b1_cam2：一直重新錨定不了）整個腳本停不下來
python sim/collect_driver.py --manifest "$RUN/world.json" --laps "${MAP_LAPS:-1}" --style smooth --speed "${DRIVE_SPEED[@]}" \
  --summary "$RUN/mapping_drive.json" --cmd-topic "$DRIVE_CMD" "${FACE[@]}" &
wait $!
python - "$RUN" <<'EOF'
import json, sys, time
from pathlib import Path
import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
run = Path(sys.argv[1])
rclpy.init()
node = rclpy.create_node("map_snapshot")
got = {}
qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
node.create_subscription(OccupancyGrid, "/map", lambda m: got.setdefault("map", m), qos)
end = time.monotonic() + 10
while "map" not in got and time.monotonic() < end:
    rclpy.spin_once(node, timeout_sec=0.2)
if "map" in got:
    data = list(got["map"].data)
    stats = {"free": data.count(0), "occupied": data.count(100), "unknown": data.count(-1)}
    (run / "map_after_mapping.json").write_text(json.dumps(stats, indent=2) + "\n")
    print("建圖圈後地圖：", stats)
else:
    print("沒有收到 /map")
EOF

LOOP="${LOOP:-0}"   # 1：建圖圈結束時迴環修正（需要 RELOC=1；建圖圈回到出發點附近）。驗證前預設關閉
if [[ "$RELOC" == 1 && "$LOOP" == 1 ]]; then
  srv_call /relocalizer/close_loop std_srvs/srv/Trigger | tail -1
  wait_loop_closed "$RUN/loop_closure.json" "$WARMUP_MSG"
fi
if [[ "$RELOC" == 1 ]]; then
  srv_call /relocalizer/localize std_srvs/srv/SetBool "{data: true}" | tail -1
fi
if [[ "$FREEZE_MAP" != 0 ]]; then
  # 導航中不再改寫地圖：定位有誤差時會在錯的位置畫出假障礙物（更新紀錄 029）；即時障礙物由 costmap 的障礙層負責。
  # FREEZE_MAP=2 只鎖建圖圈已知的格子，內部 unknown 的格子照常補（更新紀錄 041）
  srv_call /live_mapper/freeze std_srvs/srv/SetBool "{data: true}" | tail -1
fi

else
  # 載入地圖包（099）：vio_guard 在 VIO 起來後走一次恢復，relocalizer 比對載入的關鍵幀錨定；錨定前不導航
  echo "載入地圖包 $MAP_LOAD，等開機定位：$(date +%T)"
  t_boot=$(date +%s)
  for _ in $(seq 1 "${BOOT_TIMEOUT_S:-600}"); do grep -q "發布新錨點" "$RUN/reloc.log" 2>/dev/null && break; sleep 1; done
  if grep -q "發布新錨點" "$RUN/reloc.log"; then
    echo "{\"boot_anchor_wall_s\": $(( $(date +%s) - t_boot ))}" > "$RUN/boot_localize.json"
    echo "開機定位完成（$(( $(date +%s) - t_boot )) s）：$(grep -m1 "發布新錨點" "$RUN/reloc.log" | grep -o "發布新錨點.*")"
    sleep 3   # 等 tf_bridge 套用、vio_guard 回到 ok
  else
    echo "{\"boot_anchor_wall_s\": null}" > "$RUN/boot_localize.json"; echo "開機定位逾時" >&2
  fi
fi

# --- Nav2 導航 --------------------------------------------------------------
sed "s|__BT_XML__|$ROOT/nav/config/navigate_to_pose.xml|" "$ROOT/nav/config/nav2_params.yaml" > "$RUN/nav2_params.yaml"
if [[ -n "${REAL_RUN:-}" ]]; then
  # 實車的車身（同 run_real.sh 從 car.json 換 footprint）
  FOOT="$(python -c "import json; print(json.load(open('$RUN/world.json'))['footprint'])")"
  sed -i "s|      footprint: \".*\"\(.*\)$|      footprint: \"$FOOT\"\1|" "$RUN/nav2_params.yaml"
  grep -qF "footprint: \"$FOOT\"" "$RUN/nav2_params.yaml" || { echo "footprint 沒有換成實車的" >&2; exit 1; }   # -F：footprint 裡有 [ ]
fi
if [[ "${ALLOW_UNKNOWN:-0}" == 1 ]]; then
  # 探索式導航：路線可以穿過建圖圈沒看過的區域，邊走邊由即時深度補上障礙物、重新規劃
  sed -i "s|      allow_unknown: false|      allow_unknown: true|" "$RUN/nav2_params.yaml"
fi
if [[ -n "${GLOBAL_PADDING:-}" ]]; then
  # 全域 costmap 的車身外擴（只影響規劃）：inscribed 半徑 0.16 + 外擴，比這窄的縫規劃不走。位姿圖（050）讓地圖內部準了以後，
  # 原本被畫歪的障礙物擋住的 0.54 m 窄縫（比車子原地轉的直徑 0.53 m 只寬一點）變成可走，b50_s3 146 條路線有 48 條穿過、卡在縫旁有接觸
  sed -i "/^global_costmap:/,/^[a-z]/ s|^\(      footprint: .*\)$|\1\n      footprint_padding: $GLOBAL_PADDING|" "$RUN/nav2_params.yaml"
  grep -q "footprint_padding: $GLOBAL_PADDING" "$RUN/nav2_params.yaml" || { echo "GLOBAL_PADDING 沒有套用" >&2; exit 1; }
fi
if [[ "$INTERACTIVE" == 1 ]]; then
  # 互動模式要到箭頭的朝向：收緊到點朝向容許（預設 6.28 不管朝向），RPP 到點後原地轉到目標朝向（use_rotate_to_heading）
  sed -i "s|      yaw_goal_tolerance: 6.28 .*$|      yaw_goal_tolerance: ${GOAL_YAW_TOL:-0.15}|" "$RUN/nav2_params.yaml"
  grep -q "yaw_goal_tolerance: ${GOAL_YAW_TOL:-0.15}$" "$RUN/nav2_params.yaml" || { echo "GOAL_YAW_TOL 沒有套用" >&2; exit 1; }
fi
if [[ -n "${INFLATION:-}" ]]; then
  # 純相機的深度誤差讓障礙物在地圖上本來就比實際胖 10–20 cm，再膨脹 0.6 m 窄道就堵住；可改小（更新紀錄 024）
  sed -i "s|        inflation_radius: 0.6$|        inflation_radius: $INFLATION|" "$RUN/nav2_params.yaml"
fi
if [[ -n "${COST_SCALING:-}" ]]; then
  # 膨脹成本隨距離下降的速度（預設 1.5）：小一點，路線離障礙物遠一點（更新紀錄 024）
  sed -i -E "s|^        cost_scaling_factor: [0-9.]+|        cost_scaling_factor: $COST_SCALING|" "$RUN/nav2_params.yaml"
fi
if [[ "${STATIC_LAYER:-1}" == 0 ]]; then
  # 全域 costmap 不用建圖圈的靜態地圖，只用即時深度累積的障礙物：定位有 0.2–0.45 m 誤差時，靜態地圖與即時觀測的同一個
  # 障礙物在 costmap 上出現兩次，窄道被擠到不能走，RPP 一直「collision ahead」（更新紀錄 022）
  sed -i 's|      plugins: \["static_layer", "obstacle_layer", "inflation_layer"\]|      plugins: ["obstacle_layer", "inflation_layer"]|' "$RUN/nav2_params.yaml"
fi
if [[ "${CONTROLLER:-rpp}" == mppi ]]; then
  # MPPI：依 local costmap 取樣軌跡，定位有誤差、路線穿過真實障礙物時可以繞開（更新紀錄 022）
  sed -i -e "s|^    FollowPath:$|    FollowPathRPP:|" -e "s|^    FollowPathMPPI:$|    FollowPath:|" "$RUN/nav2_params.yaml"
fi
if [[ "$GUARD" == 1 ]]; then
  sed -i "s|    cmd_vel_out_topic: cmd_vel$|    cmd_vel_out_topic: cmd_vel_safe|" "$RUN/nav2_params.yaml"
fi
EXCITE="${EXCITE:-0}"   # 1：導航時注入速度激勵（控制器 → excitation → collision monitor）
if [[ "$EXCITE" == 1 ]]; then
  sed -i "s|    cmd_vel_in_topic: cmd_vel_nav|    cmd_vel_in_topic: cmd_vel_exc|" "$RUN/nav2_params.yaml"
  start excitation.log python nav/excitation.py --ros-args -p use_sim_time:=true
fi
nav2_ready() {  # bt_navigator 進入 active 才算就緒
  for _ in $(seq 1 60); do
    # ros2 CLI 偶爾一直等不到回應（b39_s77 的 service call、b47_s57 卡在 Nav2 重啟之後、到整次逾時都沒開始導航），都加上限；
    # -k：TERM 不一定收得掉（086：corr_mapfault2 s3 的 ros2 topic pub --once 100% CPU 空轉 70 分鐘，timeout 送了 TERM 一直等），5 s 後補 KILL
    timeout -k 5 10 ros2 lifecycle get /bt_navigator 2>/dev/null | grep -q "^active" && return 0
    sleep 1
  done
  return 1
}
timeout -k 5 130 python tools/wait_tf.py --timeout 120 | tee -a "$RUN/wait_tf.txt"   # 111：沒有 base_link → odom 時 Nav2 bringup 會中止
start nav2.log ros2 launch "$ROOT/nav/launch/nav.launch.py" params_file:="$RUN/nav2_params.yaml"
NAV2_PID="${PIDS[-1]}"
# 系統負載高時，生命週期切換偶爾卡住（卡在 configure behavior_server / planner_server，TF 是好的）；最多試 NAV2_TRIES 次
# （115：29 輪裡 3 輪卡住，重啟 1 次救回 2 輪，rs13_A1 重啟後仍卡、整輪 0/4）
for try in $(seq 2 "${NAV2_TRIES:-3}") ok; do
  nav2_ready && break
  [[ "$try" == ok ]] && { echo "Nav2 試了 ${NAV2_TRIES:-3} 次仍未就緒" | tee -a "$RUN/nav2_restart.txt"; break; }
  echo "Nav2 60 秒內沒有就緒，重新啟動（第 $try 次）" | tee -a "$RUN/nav2_restart.txt"
  kill -TERM -- "-$NAV2_PID" 2>/dev/null || true
  sleep 5
  kill -KILL -- "-$NAV2_PID" 2>/dev/null || true
  timeout -k 5 130 python tools/wait_tf.py --timeout 120 | tee -a "$RUN/wait_tf.txt"
  start "nav2_retry$try.log" ros2 launch "$ROOT/nav/launch/nav.launch.py" params_file:="$RUN/nav2_params.yaml"
  NAV2_PID="${PIDS[-1]}"
done
set +e
# /clock 只能有一個發布者：殘留的 throttle 也在轉發時，兩路交錯送出，Nav2 每幾秒偵測到時間倒退、清空 TF 暫存，
# 碰撞檢查一直誤判（b39_s77 殘留到 b41，更新紀錄 046）
n_clock=$(timeout -k 5 20 ros2 topic info /clock 2>/dev/null | grep -oE "Publisher count: [0-9]+" | grep -oE "[0-9]+")
if [[ "${n_clock:-0}" != 1 ]]; then
  echo "警告：/clock 有 ${n_clock:-?} 個發布者（應為 1），結果不可採用" | tee -a "$RUN/clock_publishers.txt"
fi
timeout -k 5 20 ros2 topic pub --once /vio_guard/nav_started std_msgs/msg/Empty "{}" > /dev/null 2>&1 || true
if [[ "${EXPLORE:-0}" == 1 ]]; then
  # 建圖圈後先探索房間內部（原地轉一圈補死角），再把補起來的格子鎖住、當成掃描比對的參考（更新紀錄 046）
  timeout -k 10 900 python nav/explore.py --out "$RUN/explore.json" ${EXPLORE_VIEW_CLEAR:+--view-clear "$EXPLORE_VIEW_CLEAR"} > "$RUN/explore.log" 2>&1; tail -1 "$RUN/explore.log"   # 每個視點與原地轉的紀錄留在 explore.log（102）
  [[ "$FREEZE_MAP" != 0 ]] && srv_call /live_mapper/freeze std_srvs/srv/SetBool "{data: true}" | tail -1
  [[ "$RELOC" == 1 ]] && srv_call /relocalizer/localize std_srvs/srv/SetBool "{data: true}" | tail -1
fi
if [[ "$INTERACTIVE" == 1 ]]; then
  echo "互動模式：在 Gazebo 地面上按住左鍵、往車頭方向拖、放開（目標箭頭），或在 RViz 用 2D Goal Pose；" \
       "Ctrl+C 結束（最長 ${INTERACTIVE_S:-3600} s），之後照常收尾與評估"
  timeout "${INTERACTIVE_S:-3600}" python nav/goal_marker.py --out "$RUN/goals_log.json" --world slam_lab &
  GOAL_PID=$!
  trap 'kill -INT "$GOAL_PID" 2>/dev/null' INT   # Ctrl+C 只結束互動，接著收尾
  wait "$GOAL_PID"; wait "$GOAL_PID" 2>/dev/null
  trap - INT
  nav_rc=0
else
  python nav/run_goals.py --goals "$GOALS" --out "$RUN/goals_log.json" --timeout 150 &
  wait $!
  nav_rc=$?
fi
set -e

# --- 收尾與評估 -------------------------------------------------------------
for pid in "${PIDS[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
sleep 5
python tools/export_truth.py --bag "$RUN/bag" --out "$RUN/truth.tum"
python tools/eval_nav.py --truth "$RUN/truth.tum" --manifest "$RUN/world.json" \
  --goals-log "$RUN/goals_log.json" --out "$RUN/eval_nav.json" | tail -20
python tools/eval_slam.py --truth "$RUN/truth.tum" --est "$RUN/slam_base.tum" --manifest "$RUN/world.json" \
  --sensor base --label slam_live --out-dir "$RUN" > /dev/null || true
exit "$nav_rc"
