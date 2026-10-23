#!/usr/bin/env bash
# 對一份錄影離線跑 ORB-SLAM3（單目 + IMU）並評估。用法：
#   bash scripts/run_orbslam3.sh <run 目錄> [標籤]
# 會自行切換 pixi 環境：匯出與評估用 default，ORB-SLAM3 用 orbslam。
# 結果寫到 <run>/slam/<標籤>/，評估兩條軌跡：
#   <標籤>_rt     逐幀即時位姿（行車當下拿得到的，導航用的就是這個）
#   <標籤>_final  跑完後經回環與 BA 修正的關鍵幀軌跡（地圖品質參考）
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN="$(cd "${1:?需要 run 目錄}" && pwd)"
LABEL="${2:-orbslam3}"
OUT="$RUN/slam/$LABEL"
PIXI="$(command -v pixi || echo "$HOME/.pixi/bin/pixi")"
run_default() { "$PIXI" run --manifest-path "$ROOT/pixi.toml" -e default "$@"; }
run_orbslam() { "$PIXI" run --manifest-path "$ROOT/pixi.toml" -e orbslam "$@"; }
ORB="$ROOT/third_party/ORB_SLAM3"
mkdir -p "$OUT"

[[ -f "$RUN/euroc/times.txt" ]] || run_default python "$ROOT/tools/export_euroc.py" --bag "$RUN/bag" --out "$RUN/euroc"
[[ -f "$RUN/truth.tum" ]] || run_default python "$ROOT/tools/export_truth.py" --bag "$RUN/bag" --out "$RUN/truth.tum"
run_default python "$ROOT/tools/make_orbslam3_config.py" --manifest "$RUN/world.json" --out "$OUT/settings.yaml" >/dev/null

start_wall=$(date +%s.%N)
(cd "$OUT" && run_orbslam "$ORB/Examples/Monocular-Inertial/mono_inertial_euroc" \
  "$ORB/Vocabulary/ORBvoc.txt" "$OUT/settings.yaml" "$RUN/euroc" "$RUN/euroc/times.txt" "$LABEL") \
  > "$OUT/orbslam3.log" 2>&1 || { echo "ORB-SLAM3 執行失敗，見 $OUT/orbslam3.log" >&2; tail -20 "$OUT/orbslam3.log" >&2; exit 1; }
end_wall=$(date +%s.%N)

run_default python - "$OUT" "$LABEL" <<'EOF'
import sys
from pathlib import Path
out, label = Path(sys.argv[1]), sys.argv[2]
# 關鍵幀／全幀最終軌跡：時間為 ns，IMU（body）位姿
final = [l.split() for l in (out / f"f_{label}.txt").read_text().splitlines() if l.strip()]
(out / "final.tum").write_text("".join(f"{float(r[0]) * 1e-9:.9f} " + " ".join(r[1:8]) + "\n" for r in final))
# 逐幀即時位姿：t x y z qx qy qz qw 追蹤狀態(2=OK) 慣性進度(0-3) 地圖編號
# 只取追蹤 OK 且 IMU 已初始化（世界座標已對齊重力、有公尺尺度）的幀。
# 地圖重設時編號不變但原點任意，前後不連續，所以切成「連續可用」的區段，取時間最長的一段。
rows = [l.split() for l in (out / f"rt_{label}.txt").read_text().splitlines() if l.strip()]
segments, current = [], []
for r in rows:
    if r[8] == "2" and int(r[9]) >= 1:
        current.append(r)
    elif current:
        segments.append(current)
        current = []
if current:
    segments.append(current)
duration = lambda seg: float(seg[-1][0]) - float(seg[0][0])
picked = max(segments, key=duration) if segments else []
(out / "realtime.tum").write_text("".join(" ".join(r[:8]) + "\n" for r in picked))
states = {}
for r in rows:
    states[r[8]] = states.get(r[8], 0) + 1
summary = {"frames": len(rows), "states": states, "usable_segments": len(segments),
           "segment_durations_s": [round(duration(s), 2) for s in segments],
           "picked_start_s": float(picked[0][0]) if picked else None,
           "picked_duration_s": round(duration(picked), 2) if picked else 0.0}
print(f"final {len(final)} 筆；即時 {summary}")
(out / "tracking_states.txt").write_text(f"{summary}\n")
EOF

run_default python "$ROOT/tools/eval_slam.py" --truth "$RUN/truth.tum" --est "$OUT/realtime.tum" \
  --manifest "$RUN/world.json" --sensor camera --label "${LABEL}_rt" --out-dir "$OUT" > /dev/null
run_default python "$ROOT/tools/eval_slam.py" --truth "$RUN/truth.tum" --est "$OUT/final.tum" \
  --manifest "$RUN/world.json" --sensor imu --label "${LABEL}_final" --out-dir "$OUT" > /dev/null

run_default python - "$OUT" "$LABEL" "$start_wall" "$end_wall" <<'EOF'
import json, sys
from pathlib import Path
out, label, t0, t1 = Path(sys.argv[1]), sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
states = (out / "tracking_states.txt").read_text().strip()
keys = ["ate_se3_m", "ate_posyaw_m", "scale", "rpe_1m_m", "rot_ate_deg", "end_error_m",
        "end_error_pct_of_path", "init_delay_s", "gaps", "availability"]
for kind in ("rt", "final"):
    path = out / f"eval_{label}_{kind}.json"
    report = json.loads(path.read_text())
    report["run_wall_s"] = round(t1 - t0, 2)
    report["tracking_states"] = states
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(kind, json.dumps({k: report.get(k) for k in keys}, ensure_ascii=False))
EOF
