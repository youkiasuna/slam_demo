"""彙整 outputs/runs/*/slam/*/eval_*.json，輸出 Markdown 表格與 CSV。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

COLUMNS = [
    ("run", "錄影"),
    ("label", "方法"),
    ("ate_se3_m", "ATE SE3 (m)"),
    ("ate_posyaw_m", "ATE 4DoF (m)"),
    ("scale", "尺度"),
    ("seg_scale_err", "10s 尺度誤差中位"),
    ("seg_scale_p90", "10s 尺度誤差 p90"),
    ("collapse", "塌縮段"),
    ("blowup", "暴衝段"),
    ("rpe_1m_m", "RPE/1m (m)"),
    ("rot_ate_deg", "旋轉 (°)"),
    ("end_error_pct_of_path", "終點漂移 (%)"),
    ("init_delay_s", "初始化 (s)"),
    ("gaps", "中斷次數"),
    ("availability", "可用比例"),
    ("time_ms", "每幀 p50 (ms)"),
]


def frame_time_p50_ms(slam_dir: Path) -> float | None:
    """每幀處理時間中位數：OpenVINS 讀 config/timing.txt（最後一欄為總耗時秒），ORB-SLAM3 讀 rt_*.txt 第 12 欄（ms）。"""
    values = []
    timing = slam_dir / "config" / "timing.txt"
    if timing.exists():
        for line in timing.read_text().splitlines():
            parts = line.split(",")
            if line and not line.startswith("#") and len(parts) > 1:
                values.append(1000 * float(parts[-1]))
    for rt in slam_dir.glob("rt_*.txt"):
        for line in rt.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 12:
                values.append(float(parts[11]))
    if not values:
        return None
    values.sort()
    return values[len(values) // 2]


def row_from(path: Path) -> dict:
    report = json.loads(path.read_text(encoding="utf-8"))
    run = path.parents[2].name
    time_ms = frame_time_p50_ms(path.parent)
    seg = report.get("segment_scale") or {}
    return {
        "seg_scale_err": seg.get("median_abs_err"),
        "seg_scale_p90": seg.get("p90_abs_err"),
        "collapse": seg.get("collapse_windows"),
        "blowup": seg.get("blowup_windows"),
        "run": run,
        "label": report.get("label"),
        "ate_se3_m": report.get("ate_se3_m"),
        "ate_posyaw_m": report.get("ate_posyaw_m"),
        "scale": report.get("scale"),
        "rpe_1m_m": report.get("rpe_1m_m"),
        "rot_ate_deg": report.get("rot_ate_deg"),
        "end_error_pct_of_path": report.get("end_error_pct_of_path"),
        "init_delay_s": report.get("init_delay_s"),
        "gaps": (report.get("gaps") or {}).get("count"),
        "availability": report.get("availability"),
        "time_ms": time_ms,
    }


def fmt(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path(__file__).resolve().parents[1] / "outputs" / "runs")
    parser.add_argument("--filter", default="", help="只列出錄影名稱包含此字串的結果")
    parser.add_argument("--csv", type=Path, default=None)
    args = parser.parse_args()
    rows = [row_from(p) for p in sorted(args.runs.glob("*/slam/*/eval_*.json")) if args.filter in p.parents[2].name]
    print("| " + " | ".join(title for _, title in COLUMNS) + " |")
    print("| " + " | ".join("---" for _ in COLUMNS) + " |")
    for row in rows:
        print("| " + " | ".join(fmt(row[key]) for key, _ in COLUMNS) + " |")
    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=[key for key, _ in COLUMNS])
            writer.writeheader()
            writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
