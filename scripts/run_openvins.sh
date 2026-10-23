#!/usr/bin/env bash
# 對一份錄影跑 OpenVINS 並評估。用法（pixi 環境內）：
#   bash scripts/run_openvins.sh <run 目錄> [標籤]
# run 目錄需含 bag/ 與 world.json（record_sim.sh 的輸出）。結果寫到 <run>/slam/<標籤>/。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN="$(cd "${1:?需要 run 目錄}" && pwd)"
LABEL="${2:-openvins}"
OUT="$RUN/slam/$LABEL"
RATE="${PLAY_RATE:-1.0}"
mkdir -p "$OUT"

source "$ROOT/third_party/ws/install/setup.bash"
python "$ROOT/tools/make_openvins_config.py" --manifest "$RUN/world.json" --out "$OUT/config" >/dev/null
[[ -f "$RUN/truth.tum" ]] || python "$ROOT/tools/export_truth.py" --bag "$RUN/bag" --out "$RUN/truth.tum"

PIDS=()
cleanup() {
  for pid in "${PIDS[@]}"; do kill -INT -- "-$pid" 2>/dev/null || true; done
  sleep 2
  for pid in "${PIDS[@]}"; do kill -KILL -- "-$pid" 2>/dev/null || true; done
}
trap cleanup EXIT

setsid ros2 run ov_msckf run_subscribe_msckf --ros-args -r __ns:=/ov_msckf \
  -p use_sim_time:=true -p verbosity:=INFO -p use_stereo:=false -p max_cameras:=1 \
  -p config_path:="$OUT/config/estimator_config.yaml" >"$OUT/openvins.log" 2>&1 &
PIDS+=("$!")
setsid python "$ROOT/tools/pose_logger.py" --topic /ov_msckf/poseimu --type pose_cov \
  --out "$OUT/estimate.tum" --stats "$OUT/logger_stats.json" >"$OUT/logger.log" 2>&1 &
LOGGER="$!"
PIDS+=("$LOGGER")
sleep 3

start_wall=$(date +%s.%N)
ros2 bag play "$RUN/bag" --clock 200 --rate "$RATE" \
  --topics /clock /camera/image_raw /imu/data >"$OUT/play.log" 2>&1
end_wall=$(date +%s.%N)
sleep 2
kill -INT -- "-$LOGGER" 2>/dev/null || true
for _ in $(seq 1 10); do kill -0 "$LOGGER" 2>/dev/null || break; sleep 0.5; done

if [[ ! -s "$OUT/estimate.tum" ]]; then
  echo "OpenVINS 沒有輸出任何位姿，見 $OUT/openvins.log" >&2
  tail -20 "$OUT/openvins.log" >&2
  exit 1
fi

sensor_xyz=$(python -c "import json;print(*json.load(open('$RUN/world.json'))['imu']['xyz_in_base'])")
python "$ROOT/tools/eval_slam.py" --truth "$RUN/truth.tum" --est "$OUT/estimate.tum" \
  --sensor-xyz-in-base $sensor_xyz --label "$LABEL" --out-dir "$OUT" > "$OUT/eval_stdout.json"
python - "$OUT" "$start_wall" "$end_wall" "$RATE" <<'EOF'
import json, sys
from pathlib import Path
out, t0, t1, rate = Path(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
label = out.name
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
logger = out / "logger_stats.json"
if logger.exists():
    report["pose_latency"] = json.loads(logger.read_text())["latency_sim_s"]
(out / f"eval_{label}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
keys = ["ate_se3_m", "ate_posyaw_m", "scale", "rpe_1m_m", "rot_ate_deg", "end_error_m",
        "end_error_pct_of_path", "init_delay_s", "gaps", "coverage", "frame_time_ms"]
print(json.dumps({k: report.get(k) for k in keys}, indent=2, ensure_ascii=False))
EOF
