"""OpenVINS 參數掃描（更新紀錄 062）：同一批錄影對每組覆蓋各跑一次 scripts/run_openvins.sh，彙整成排名表。

實車沒有真值，指標：
- 錄影是繞一圈回到出發點（地上貼膠帶當起終點，錄影資料夾放 reference.json：{"closed_loop": true}）→ 終點離出發點的距離
  佔路程的百分比（漂移，越小越好）；
- reference.json 再給 "path_length_m"（捲尺量的路線長，例如繞桌子一圈）→ 尺度誤差 |估計路程 / 實際 − 1|；
- 沒有輸出位姿（初始化失敗、發散到崩潰）算失敗。
模擬錄影（有 truth.tum）用 ATE，可以先在模擬上試這個工具。

一次只跑一組（OpenVINS 吃 CPU，同時跑會互相拖慢、結果不準）。

實車錄影資料夾裡的 car/car.json 是錄影當時的快照；之後校正寫回 hw/car.yaml 的值（時間差、相機角度、IMU 雜訊、openvins_set）
要用在舊錄影上，所以預設用目前的 car.yaml 重新產生清單（--car），只有相機內參沿用錄影當時的（影像錄的時候已經照那組內參去畸變）。
IMU 軸向是錄影時由 esp32_bridge 套用的，改了 imu.axes 要重新錄影。

  pixi run python tools/tune_openvins.py --runs outputs/real/<run1> outputs/real/<run2> [--grid slam/openvins/tune_real.yaml] [--wheel]
  pixi run python tools/tune_openvins.py --runs ... --only base sigma_px_2      # 只跑其中幾組
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def score(report: dict, ref: dict) -> dict:
    """單次結果 → 指標；越小越好的 primary。"""
    if not report.get("real"):
        ate = report.get("ate_se3_m")
        return {"primary": ate, "ate_se3_m": ate, "scale": report.get("scale")}
    out = {"path_length_m": report.get("path_length_m"), "end_to_start_m": report.get("end_to_start_m")}
    if ref.get("closed_loop"):
        out["drift_pct"] = report.get("end_to_start_pct_of_path")
    if ref.get("path_length_m") and report.get("path_length_m"):
        out["scale_err_pct"] = round(100 * abs(report["path_length_m"] / ref["path_length_m"] - 1), 2)
    parts = [v for k, v in out.items() if k in ("drift_pct", "scale_err_pct") and v is not None]
    out["primary"] = sum(parts) if parts else None
    return out


CAMERA_FROM_RUN = ("width", "height", "fx", "fy", "cx", "cy", "horizontal_fov_rad", "rate_hz")


def merged_manifest(run: Path, car_path: Path, out_dir: Path) -> Path | None:
    """目前 car.yaml 的清單 + 錄影當時的相機內參；不是實車錄影（沒有 car/car.json）時回傳 None（照原本的 world.json）。"""
    snap = run / "car" / "car.json"
    if not snap.exists():
        return None
    import sys
    sys.path.insert(0, str(ROOT))
    from hw.make_car_manifest import build_manifest
    fresh = build_manifest(yaml.safe_load(car_path.read_text(encoding="utf-8")))
    old = json.loads(snap.read_text(encoding="utf-8"))
    fresh["camera"].update({k: old["camera"][k] for k in CAMERA_FROM_RUN if k in old["camera"]})
    path = out_dir / f"manifest_{run.name}.json"
    path.write_text(json.dumps(fresh, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def run_one(run: Path, name: str, overrides: str, wheel: bool, log_dir: Path, manifest: Path | None = None) -> dict:
    label = f"tune_{name}"
    env = {**os.environ, "OV_SET": overrides}
    if manifest is not None:
        env["MANIFEST"] = str(manifest)
    if wheel:
        env["OV_WHEEL"] = "1"
    t0 = time.time()
    with open(log_dir / f"{run.name}_{name}.log", "w") as log:
        rc = subprocess.run(["bash", str(ROOT / "scripts" / "run_openvins.sh"), str(run), label],
                            env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    path = run / "slam" / label / f"eval_{label}.json"
    if rc != 0 or not path.exists():
        return {"ok": False, "rc": rc, "wall_s": round(time.time() - t0, 1)}
    report = json.loads(path.read_text(encoding="utf-8"))
    return {"ok": True, "wall_s": round(time.time() - t0, 1), "report": report}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--grid", type=Path, default=ROOT / "slam" / "openvins" / "tune_real.yaml")
    parser.add_argument("--only", nargs="+", help="只跑這幾組（grid 裡的名稱）")
    parser.add_argument("--wheel", action="store_true", help="加 OV_WHEEL=1（錄影要有 /wheel/odom）")
    parser.add_argument("--car", type=Path, default=ROOT / "hw" / "car.yaml", help="用這份 car.yaml 重新產生實車清單")
    parser.add_argument("--use-run-manifest", action="store_true", help="改用錄影資料夾裡當時的 car/car.json")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    grid = yaml.safe_load(args.grid.read_text(encoding="utf-8"))
    if args.only:
        missing = [n for n in args.only if n not in grid]
        if missing:
            parser.error(f"grid 裡沒有：{missing}")
        grid = {n: grid[n] for n in args.only}
    out = args.out or ROOT / "outputs" / "calib" / f"tune_{time.strftime('%Y%m%d_%H%M%S')}"
    (out / "logs").mkdir(parents=True, exist_ok=True)
    manifests = {run: (None if args.use_run_manifest else merged_manifest(run, args.car, out)) for run in args.runs}
    rows = []
    total = len(grid) * len(args.runs)
    k = 0
    for name, overrides in grid.items():
        for run in args.runs:
            k += 1
            ref_path = run / "reference.json"
            ref = json.loads(ref_path.read_text(encoding="utf-8")) if ref_path.exists() else {}
            print(f"[{k}/{total}] {name} @ {run.name}", flush=True)
            r = run_one(run, name, overrides or "", args.wheel, out / "logs", manifests[run])
            row = {"set": name, "overrides": overrides, "run": run.name, "ok": r["ok"], "wall_s": r["wall_s"]}
            if r["ok"]:
                row.update(score(r["report"], ref))
            rows.append(row)
            (out / "results.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    # 每組彙整：失敗數、primary 的平均（失敗的不算平均，另外列）
    summary = []
    for name in grid:
        mine = [r for r in rows if r["set"] == name]
        vals = [r["primary"] for r in mine if r["ok"] and r.get("primary") is not None and math.isfinite(r["primary"])]
        summary.append({"set": name, "fail": sum(not r["ok"] for r in mine), "n": len(mine),
                        "mean": round(sum(vals) / len(vals), 3) if vals else None,
                        "worst": round(max(vals), 3) if vals else None})
    summary.sort(key=lambda s: (s["fail"], s["mean"] if s["mean"] is not None else math.inf))
    metric = "ATE (m)" if rows and "ate_se3_m" in rows[0] else "漂移 % + 尺度誤差 %"
    lines = [f"# OpenVINS 參數掃描（{time.strftime('%Y-%m-%d %H:%M')}）", "",
             f"錄影：{', '.join(r.name for r in args.runs)}；指標：{metric}（越小越好）；OV_WHEEL={int(args.wheel)}", "",
             "| 排名 | 組別 | 覆蓋 | 失敗 | 平均 | 最差 |", "| --- | --- | --- | --- | --- | --- |"]
    for i, s in enumerate(summary, 1):
        lines.append(f"| {i} | {s['set']} | `{grid[s['set']] or '（預設）'}` | {s['fail']}/{s['n']} | {s['mean']} | {s['worst']} |")
    lines += ["", "## 每次結果", "", "| 組別 | 錄影 | 結果 |", "| --- | --- | --- |"]
    for r in rows:
        detail = {k: v for k, v in r.items() if k not in ("set", "run", "overrides", "ok")}
        lines.append(f"| {r['set']} | {r['run']} | {'失敗' if not r['ok'] else json.dumps(detail, ensure_ascii=False)} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:6 + len(summary)]))
    print(f"\n完整結果：{out}/summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
