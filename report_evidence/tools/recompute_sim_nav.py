"""重算模擬閉環導航 27 輪（更新紀錄 086：手機單目 4 批）的到達與到點誤差，直接讀每輪的 eval_nav.json。

資料：outputs/nav/corr_phone_{a,a2,b,c,d}_mono_s*/eval_nav.json（outputs/ 不進 git）。
第 1 批 = corr_phone_a（s57、s77 開跑失敗，用 corr_phone_a2 補跑）；第 2、3、4 批 = b、c、d（第 4 批沒有 s77）。
到點誤差 goal_error_m 是 Gazebo 真值座標下的距離（只給評估用，不進 SLAM / 導航）。
只用標準函式庫：python3 report_evidence/tools/recompute_sim_nav.py
"""
import csv
import glob
import json
import os
import statistics
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "report_evidence", "experiment_results", "sim_navigation")
SEEDS = [3, 11, 21, 33, 42, 57, 77]
BATCH = {1: "a", 2: "b", 3: "c", 4: "d"}


def run_dir(batch: int, seed: int) -> str | None:
    letters = [BATCH[batch]] + (["a2"] if batch == 1 and seed in (57, 77) else [])
    for L in reversed(letters):      # 補跑（a2）優先
        hits = sorted(glob.glob(os.path.join(ROOT, "outputs/nav", f"corr_phone_{L}_mono_s{seed}_*")))
        hits = [h for h in hits if os.path.exists(os.path.join(h, "eval_nav.json"))]
        if hits:
            return hits[-1]
    return None


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    goal_rows, run_rows = [], []
    for b in (1, 2, 3, 4):
        for s in SEEDS:
            d = run_dir(b, s)
            if d is None:
                run_rows.append(dict(batch=b, seed=s, run="", note="沒有 eval_nav.json（未跑或失敗）"))
                continue
            ev = json.load(open(os.path.join(d, "eval_nav.json")))
            run_rows.append(dict(batch=b, seed=s, run=os.path.relpath(d, ROOT), goals_total=ev["goals_total"],
                                 goals_succeeded=ev["goals_succeeded"], goals_within_0p2m=ev["goals_within_0p2m"],
                                 collision_samples=ev["collision_samples"], min_clearance_m=round(ev["min_clearance_m"], 4),
                                 path_length_m=round(ev["path_length_m"], 2), note=""))
            for i, g in enumerate(ev["goals"], 1):
                goal_rows.append(dict(batch=b, seed=s, goal_index=i, run=os.path.relpath(d, ROOT), status=g["status"],
                                      goal_x=g["goal"][0], goal_y=g["goal"][1], duration_s=g.get("duration_s"),
                                      goal_error_m=g.get("goal_error_m")))
    for name, rows in (("per_run.csv", run_rows), ("per_goal.csv", goal_rows)):
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    lines = ["| 批次 | 輪數 | 目標 | 系統判定到達 | 0.2 m 內（世界真值） | 到點誤差中位（m） | 有接觸的輪數 |", "|---|---|---|---|---|---|---|"]
    tot = dict(r=0, g=0, ok=0, w=0, c=0)
    allerr = []
    for b in (1, 2, 3, 4):
        rr = [r for r in run_rows if r["batch"] == b and r["run"]]
        gg = [g for g in goal_rows if g["batch"] == b]
        ok = sum(1 for g in gg if g["status"] == "succeeded")
        errs = [g["goal_error_m"] for g in gg if g["status"] == "succeeded" and g["goal_error_m"] is not None]
        w = sum(1 for e in errs if e <= 0.2)
        c = sum(1 for r in rr if r["collision_samples"] > 0)
        lines.append(f"| 第 {b} 批 | {len(rr)} | {len(gg)} | {ok}/{len(gg)} | {w} | {statistics.median(errs):.3f} | {c} |")
        tot["r"] += len(rr); tot["g"] += len(gg); tot["ok"] += ok; tot["w"] += w; tot["c"] += c
        allerr += errs
    lines.append(f"| **合計** | {tot['r']} | {tot['g']} | {tot['ok']}/{tot['g']} | {tot['w']} | {statistics.median(allerr):.3f} | {tot['c']} |")
    txt = "\n".join(lines)
    open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    sys.exit(main())
