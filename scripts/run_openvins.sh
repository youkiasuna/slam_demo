#!/usr/bin/env bash
# 對一份錄影跑 OpenVINS 並評估。用法（pixi 環境內）：
#   bash scripts/run_openvins.sh <run 目錄> [標籤]
# run 目錄需含 bag/ 與 world.json（record_sim.sh 的輸出）。結果寫到 <run>/slam/<標籤>/。
# 實車錄影（run_real.sh RECORD_ONLY=1，更新紀錄 060）：MANIFEST=<run>/car/car.json（沒有 world.json 時自動用它）。
#   沒有真值：不算 ATE，改報路程與終點離出發點的距離（建圖圈回到出發點時就是漂移）；OV_WHEEL=1 直接用錄到的 /wheel/odom（ESP32）。
# 環境變數 OV_SET="key=value key=value" 可臨時覆蓋設定。
# PLAY_START=<秒>：從錄影第幾秒開始播（實車錄影前面常有一大段靜止等待，OpenVINS 初始化只需要開車前幾秒靜止，070）。
# PLAY_DURATION=<秒>：只播這麼久（074：一份錄影裡挑一段）。
# OV_HINTS=rot | rot_still：依錄影裡的 /cmd_vel 送原地轉（與靜止）提示（tools/hint_replay.py，和實車即時跑時一樣，072 / 074）。
# OV_FLOOR=1：地板視覺里程計（tools/floor_odom.py）當輪速計發 /wheel/odom、開 use_wheel（075）；存 <輸出>/floor_odom.csv。
# OV_IMU_YAW=<度>：播放時把 /imu/data 繞 z 轉回車身方向（tools/imu_rotate.py）。2026-11-26 前的實車錄影晶片 Y 朝前、
#   axes 卻填 "x,y,z"，要給 -90（075）；輪速更新假設 IMU 座標 = 車身座標，所以不能只靠 manifest 的 imu.data_yaw_deg。
# OV_STEREO=1：用錄影裡的雙目（cam0 + cam1，場景要用 STEREO_BASELINE 錄，更新紀錄 056）。
# OV_DEGRADE=phone：影像先經過 tools/camera_degrade.py 變成像手機拍的（捲簾快門、動態模糊、雜訊、JPEG、時間偏移與抖動，
#   更新紀錄 061）；可再加覆蓋，例如 OV_DEGRADE="phone readout_s=0 jpeg=0"。
# 同時跑多組時給每組不同的 SLAM_DOMAIN_ID（pixi 啟動時會把 ROS_DOMAIN_ID 設回 61，所以不能直接用它），
# 否則每組會收到其他組播放的重複 IMU 資料，時間差為 0 而算出 NaN。
set -euo pipefail
export ROS_DOMAIN_ID="${SLAM_DOMAIN_ID:-$ROS_DOMAIN_ID}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN="$(cd "${1:?需要 run 目錄}" && pwd)"
LABEL="${2:-openvins}"
OUT="$RUN/slam/$LABEL"
RATE="${PLAY_RATE:-1.0}"
START="${PLAY_START:-0}"
mkdir -p "$OUT"
MANIFEST="${MANIFEST:-$RUN/world.json}"
[[ -f "$MANIFEST" || ! -f "$RUN/car/car.json" ]] || MANIFEST="$RUN/car/car.json"
REAL="$(python -c 'import json, sys; print(int(bool(json.load(open(sys.argv[1])).get("real"))))' "$MANIFEST")"

# colcon 產生的 setup 腳本會讀未設定的變數，暫時關掉 nounset
set +u
source "$ROOT/third_party/ws/install/setup.bash"
set -u
set_args=()
STEREO="${OV_STEREO:-0}"
# 雙目一律關外參線上校正（056：開著時基線變自由變數、尺度錯 8–20%）；放在 OV_SET 前面，要開可以用 OV_SET 覆蓋。
# 065 重跑時直接呼叫本腳本漏了這個設定，雙目結果全部作廢，所以改成這裡預設
[[ "$STEREO" == 1 ]] && set_args+=(--set calib_cam_extrinsics=false)
for kv in ${OV_SET:-}; do set_args+=(--set "$kv"); done
play_topics=(/camera/image_raw /imu/data)
[[ "$REAL" == 1 ]] || play_topics+=(/clock)
if [[ "$STEREO" == 1 ]]; then
  set_args+=(--stereo)
  play_topics+=(/camera_right/image_raw)
  ov_cams=(-p use_stereo:=true -p max_cameras:=2)
else
  ov_cams=(-p use_stereo:=false -p max_cameras:=1)
fi
# OV_WHEEL=1：輪速編碼器當成車身速度量測（更新紀錄 058）。模擬：tools/wheel_encoder.py（錄影要有 /wheel/joint_states）；
# 實車：錄影裡 esp32_bridge 發的 /wheel/odom（同一種算法，060）。
# OV_WHEEL_CPR 每圈脈衝數、OV_WHEEL_WINDOW 測速視窗（s）；量測雜訊用 OV_SET 的 wheel_sigma_*
# OV_WHEEL_ARGS="radius_scale=1.05 stamp_offset_s=0.05 stamp_jitter_s=0.01 speed_noise=0.05"：模擬編碼器的實車誤差（更新紀錄 063）
WHEEL="${OV_WHEEL:-0}"
if [[ "$WHEEL" == 1 ]]; then
  set_args+=(--set use_wheel=true)
  if [[ "$REAL" == 1 ]]; then play_topics+=(/wheel/odom); else play_topics+=(/wheel/joint_states); fi
  # 錄影沒有輪速就停：不然 use_wheel 開著卻沒有量測，結果等於沒有編碼器（059 第一次的 80° 視角錄影就是這樣）
  if ! ros2 bag info "$RUN/bag" 2>/dev/null | grep -q "Topic: ${play_topics[-1]} "; then
    echo "錄影裡沒有 ${play_topics[-1]}，不能跑 OV_WHEEL=1" >&2
    exit 2
  fi
  # 編碼器速度蓋在測速視窗中點，視窗大時比影像晚 W/2；濾波器配對容許（wheel_window，預設 0.05 s）要跟著放寬，
  # 否則一筆都配不到（20 格碼盤、視窗 0.5 s 時完全沒有更新，更新紀錄 058）
  ww="$(awk -v w="${OV_WHEEL_WINDOW:-0.1}" 'BEGIN { if (w > 0.1) print w / 2 + 0.05 }')"
  [[ -n "$ww" ]] && set_args+=(--set "wheel_window=$ww")
fi
FLOOR="${OV_FLOOR:-0}"
if [[ "$FLOOR" == 1 ]]; then
  [[ "$WHEEL" == 1 ]] && { echo "OV_FLOOR 和 OV_WHEEL 不能同時開（都發 /wheel/odom）" >&2; exit 1; }
  # 地板速度蓋在兩張畫面的中點（比新畫面早 33 ms）；OpenVINS 處理新畫面時那筆可能還沒送到，只剩早 100 ms 的前一筆，
  # 預設配對容許 0.05 s 會漏掉約 2/3 的更新（075 第一次：A 段只更新約 600 次）→ 放寬到 0.12 s（放在最前面，OV_SET 可覆蓋）
  set_args=(--set wheel_window=0.12 "${set_args[@]}" --set use_wheel=true)
fi
python "$ROOT/tools/make_openvins_config.py" --manifest "$MANIFEST" --out "$OUT/config" "${set_args[@]}" \
  ${OV_ACCEL_SCALE:+--accel-scale $OV_ACCEL_SCALE} >/dev/null
remaps=()
degrade_args=()
[[ -n "${OV_IMU_YAW:-}" ]] && remaps+=(/imu/data:=/imu/data_raw)
if [[ -n "${OV_DEGRADE:-}" ]]; then
  remaps+=(/camera/image_raw:=/camera/image_clean)
  [[ "$STEREO" == 1 ]] && remaps+=(/camera_right/image_raw:=/camera_right/image_clean)
  degrade_args=(-p fx:="$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["camera"]["fx"])' "$MANIFEST")")
  # 覆蓋參數整串交給節點解析（同一個鍵各給一個 -p 時，型別不同的第二次不會生效，更新紀錄 067）
  degrade_args+=(-p "spec:=$OV_DEGRADE")
  python -c 'import sys; sys.path.insert(0, sys.argv[1]); from camera_degrade import parse_spec; parse_spec(sys.argv[2])' "$ROOT/tools" "$OV_DEGRADE"
fi
play_remap=(); [[ ${#remaps[@]} -gt 0 ]] && play_remap=(--remap "${remaps[@]}")
echo "${OV_SET:-} floor=$FLOOR imu_yaw=${OV_IMU_YAW:-0} hints=${OV_HINTS:-none} play=${START}+${PLAY_DURATION:-all} accel_scale=${OV_ACCEL_SCALE:-1 1 1} stereo=$STEREO wheel=$WHEEL cpr=${OV_WHEEL_CPR:-1320} window=${OV_WHEEL_WINDOW:-0.1} wheel_args=${OV_WHEEL_ARGS:-none} degrade=${OV_DEGRADE:-none}" > "$OUT/overrides.txt"
[[ "$REAL" == 1 || -f "$RUN/truth.tum" ]] || python "$ROOT/tools/export_truth.py" --bag "$RUN/bag" --out "$RUN/truth.tum"

# 注意：非互動式 bash 放到背景的程式會忽略 SIGINT，所以一律用 SIGTERM 讓它們正常收尾
PIDS=()
cleanup() {
  for pid in "${PIDS[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
  sleep 2
  for pid in "${PIDS[@]}"; do kill -KILL -- "-$pid" 2>/dev/null || true; done
}
trap cleanup EXIT

setsid ros2 run ov_msckf run_subscribe_msckf --ros-args -r __ns:=/ov_msckf \
  -p use_sim_time:=true -p verbosity:=INFO "${ov_cams[@]}" \
  -p config_path:="$OUT/config/estimator_config.yaml" >"$OUT/openvins.log" 2>&1 &
PIDS+=("$!")
if [[ "$WHEEL" == 1 && "$REAL" == 0 ]]; then
  setsid python "$ROOT/tools/wheel_encoder.py" --ros-args -p use_sim_time:=true \
    -p counts_per_rev:="${OV_WHEEL_CPR:-1320}" -p window_s:="${OV_WHEEL_WINDOW:-0.1}" \
    $(for kv in ${OV_WHEEL_ARGS:-}; do printf -- '-p %s ' "${kv/=/:=}"; done) >"$OUT/wheel_encoder.log" 2>&1 &
  PIDS+=("$!")
fi
if [[ -n "${OV_IMU_YAW:-}" ]]; then
  setsid python "$ROOT/tools/imu_rotate.py" --ros-args -p use_sim_time:=true -p yaw_deg:="$OV_IMU_YAW" >"$OUT/imu_rotate.log" 2>&1 &
  PIDS+=("$!")
fi
if [[ "$FLOOR" == 1 ]]; then
  setsid python "$ROOT/tools/floor_odom.py" --ros-args -p use_sim_time:=true -p manifest:="$MANIFEST" \
    -p csv:="$OUT/floor_odom.csv" >"$OUT/floor_odom.log" 2>&1 &
  FLOOR_PID="$!"
  PIDS+=("$FLOOR_PID")
fi
if [[ -n "${OV_DEGRADE:-}" ]]; then
  setsid python "$ROOT/tools/camera_degrade.py" --ros-args -p use_sim_time:=true "${degrade_args[@]}" >"$OUT/camera_degrade.log" 2>&1 &
  DEGRADE_PID="$!"
  PIDS+=("$DEGRADE_PID")
fi
setsid python "$ROOT/tools/pose_logger.py" --topic /ov_msckf/poseimu --type pose_cov \
  --out "$OUT/estimate.tum" --stats "$OUT/logger_stats.json" >"$OUT/logger.log" 2>&1 &
LOGGER="$!"
PIDS+=("$LOGGER")
# 錄下位姿與 3D 特徵點，給 tools/rescale_depth.py 校正單目深度的尺度
setsid ros2 bag record --use-sim-time -s mcap -o "$OUT/slam_bag" \
  /ov_msckf/poseimu /ov_msckf/points_slam /ov_msckf/points_msckf >"$OUT/slam_bag.log" 2>&1 &
SLAMBAG="$!"
PIDS+=("$SLAMBAG")
sleep 3

start_wall=$(date +%s.%N)
if [[ -n "${OV_HINTS:-}" ]]; then
  setsid python "$ROOT/tools/hint_replay.py" "$RUN/bag" "$OV_HINTS" >"$OUT/hints.log" 2>&1 &
  HINT_PID="$!"
  PIDS+=("$HINT_PID")
  sleep 2
fi
dur_args=(); [[ -n "${PLAY_DURATION:-}" ]] && dur_args=(--playback-duration "$PLAY_DURATION")
ros2 bag play "$RUN/bag" --clock "${PLAY_CLOCK_HZ:-200}" --rate "$RATE" --start-offset "$START" "${dur_args[@]}" \
  --topics "${play_topics[@]}" "${play_remap[@]}" >"$OUT/play.log" 2>&1
end_wall=$(date +%s.%N)
sleep 2
kill -TERM -- "-$LOGGER" "-$SLAMBAG" 2>/dev/null || true
[[ -n "${HINT_PID:-}" ]] && { kill -INT -- "-$HINT_PID" 2>/dev/null || true; }
if [[ -n "${FLOOR_PID:-}" ]]; then   # 地板里程收到 INT 才會存 floor_odom.csv
  kill -INT -- "-$FLOOR_PID" 2>/dev/null || true
  for _ in $(seq 1 10); do kill -0 "$FLOOR_PID" 2>/dev/null || break; sleep 0.5; done
fi
for _ in $(seq 1 20); do kill -0 "$LOGGER" 2>/dev/null || kill -0 "$SLAMBAG" 2>/dev/null || break; sleep 0.5; done
if [[ -n "${DEGRADE_PID:-}" ]]; then
  # 劣化節點先結束，讓它印出總張數（報告的 degrade_frames_ratio 用，更新紀錄 065）
  kill -INT -- "-$DEGRADE_PID" 2>/dev/null || true
  for _ in $(seq 1 10); do kill -0 "$DEGRADE_PID" 2>/dev/null || break; sleep 0.5; done
fi

if [[ ! -s "$OUT/estimate.tum" ]]; then
  echo "OpenVINS 沒有輸出任何位姿，見 $OUT/openvins.log" >&2
  tail -20 "$OUT/openvins.log" >&2
  exit 1
fi

if [[ "$REAL" == 0 ]]; then
  python "$ROOT/tools/eval_slam.py" --truth "$RUN/truth.tum" --est "$OUT/estimate.tum" \
    --manifest "$MANIFEST" --sensor imu --label "$LABEL" --out-dir "$OUT" > "$OUT/eval.log"
fi
python - "$OUT" "$start_wall" "$end_wall" "$RATE" "$REAL" <<'EOF'
import json, sys
from pathlib import Path
import numpy as np
out, t0, t1, rate = Path(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
label = out.name
if sys.argv[5] == "1":
    # 實車沒有真值：路程、終點離出發點（繞一圈回到出發點時 = 漂移）、時間長度
    est = np.loadtxt(out / "estimate.tum", ndmin=2)
    xy = est[:, 1:3]
    path = float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1)))
    end = float(np.linalg.norm(xy[-1] - xy[0]))
    report = {"label": label, "real": True, "duration_s": round(float(est[-1, 0] - est[0, 0]), 2), "poses": len(est),
              "path_length_m": round(path, 3), "end_to_start_m": round(end, 3),
              "end_to_start_pct_of_path": round(100 * end / path, 2) if path > 0 else None}
else:
    report = json.loads((out / f"eval_{label}.json").read_text())
report["play_wall_s"] = round(t1 - t0, 2)
report["play_rate"] = rate
timing = out / "config" / "timing.txt"
if timing.exists():
    # OpenVINS timing.txt：每行 timestamp, 各階段耗時..., total（秒）
    rows = [l.split(",") for l in timing.read_text().splitlines() if l and not l.startswith("#")]
    totals = sorted(float(r[-1]) for r in rows if len(r) > 1)
    if totals:
        report["frame_time_ms"] = {"p50": 1000 * totals[len(totals) // 2],
                                   "p95": 1000 * totals[int(0.95 * (len(totals) - 1))],
                                   "max": 1000 * totals[-1], "frames": len(totals)}
degrade_log = out / "camera_degrade.log"
if degrade_log.exists():
    # 劣化節點實際發出的張數 / 錄影裡的影像張數：低於 0.97 表示掉幀，結果混著掉幀的影響（更新紀錄 065）
    import re, yaml
    counts = re.findall(r"劣化 (\d+) 張", degrade_log.read_text(errors="replace"))
    meta = yaml.safe_load((out.parents[1] / "bag" / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
    cams = {"/camera/image_raw", "/camera_right/image_raw"} if "stereo=1" in (out / "overrides.txt").read_text() else {"/camera/image_raw"}
    total = sum(t["message_count"] for t in meta["topics_with_message_count"] if t["topic_metadata"]["name"] in cams)
    if counts and total:
        report["degrade_frames_ratio"] = round(int(counts[-1]) / total, 4)
        if report["degrade_frames_ratio"] < 0.97:
            print(f"警告：劣化節點只發出 {report['degrade_frames_ratio']:.1%} 的影像（掉幀），這組結果混著掉幀的影響", file=sys.stderr)
    # 節點實際用的參數（067：以前的逐項拆解參數沒有生效，只看 overrides.txt 看不出來）
    import ast
    used = re.search(r"手機相機劣化：(\{.*?\})", degrade_log.read_text(errors="replace"))
    if used:
        report["degrade_params"] = ast.literal_eval(used.group(1))
logger = out / "logger_stats.json"
if logger.exists():
    report["pose_latency"] = json.loads(logger.read_text())["latency_sim_s"]
(out / f"eval_{label}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
keys = ["path_length_m", "end_to_start_m", "end_to_start_pct_of_path", "duration_s"] if report.get("real") else ["ate_se3_m", "ate_posyaw_m", "scale", "rpe_1m_m", "rot_ate_deg", "end_error_m",
        "end_error_pct_of_path", "init_delay_s", "gaps", "availability", "frame_time_ms", "degrade_frames_ratio"]
print(json.dumps({k: report.get(k) for k in keys}, indent=2, ensure_ascii=False))
EOF
