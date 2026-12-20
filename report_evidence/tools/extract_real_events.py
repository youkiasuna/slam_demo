"""從實車錄影的原始 log 抽出事件（只讀 outputs/real/*，不改任何檔案，只用標準函式庫）：

1. real_robot_demo/real_nav_goals_by_run.csv   每個 run 的 Nav2 目標（nav2.log 的 Begin navigating / Goal succeeded / failed / canceled）與
                                               使用者目標（goals_log.json）。
2. real_robot_demo/boot_localize_by_run.csv    開機定位耗時（boot_localize.json，只有「成功」才會寫耗時；失敗沒有檔案或寫 null）。
3. failure_analysis/vio_guard_events_all_runs.csv   vio_guard.log 的失效、停車、恢復、卡住、資料停住事件，含時間戳。

「重播」= run 資料夾內有 replay.log（scripts/run_real.sh 的 REPLAY_BAG，不接硬體、用舊錄影），不算實車。
時間戳是 log 裡的系統時間（use_sim_time=false，單位秒，epoch）。local_time 用執行這個腳本的電腦時區。
"""
import csv
import datetime
import glob
import json
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REAL = os.path.join(ROOT, "outputs", "real")
RD = os.path.join(ROOT, "report_evidence")

# 報告 3.9 節使用的統計窗口（更新紀錄 179 的分日統計）：12-14 到 12-16 的導航目標；開機定位 12-14 到 12-17
EV = [
    ("speed_mismatch", r"VIO 速度與指令不符，判定 VIO 失效（第 (\d+) 次）"),
    ("output_lost", r"VIO 輸出中斷，判定 VIO 失效（第 (\d+) 次）"),
    ("recover_timeout", r"(\d+) 秒內沒有重新錨定，判定 VIO 失效（第 (\d+) 次）"),
    ("scale_collapse", r"尺度塌縮.*判定 VIO 失效（第 (\d+) 次）"),
    ("drift_in_recovery", r"恢復中車子沒有平移.*判定 VIO 失效（第 (\d+) 次）"),
    ("startup_gap", r"建圖圈起步.*判定 VIO 失效（第 (\d+) 次）"),
    ("boot_fail", r"載入地圖包：開機定位，判定 VIO 失效（第 (\d+) 次）"),
    ("stall", r"判定卡住（第 (\d+) 次）"),
    ("sensor_stale_stop", r"感測器資料停住"),
    ("sensor_resume", r"停車等資料結束"),
    ("recovery_stop", r"recovery_motion=manual：停車等 VIO 重新初始化"),
    ("vio_back", r"VIO 已回來"),
    ("reanchored", r"已重新錨定"),
    ("boot_localizing", r"載入地圖包：開機定位：停車"),
    ("still_hint", r"車子靜止但 VIO 估計速度 ([\d.]+) m/s，啟用靜止提示（第 (\d+) 次）"),
    ("backup_unstick", r"導航中 \d+ 秒沒有移動：倒退"),
    ("summary", r"失效次數 (\d+)"),
]
EVC = [(k, re.compile(p)) for k, p in EV]
LINE = re.compile(r"^\[(INFO|WARN|ERROR)\] \[(\d{10}\.\d+)\] \[vio_guard\]: (.*)$")


def lt(ts: float) -> str:
    return datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def run_info(d: str) -> dict:
    n = os.path.basename(d.rstrip("/"))
    m = re.search(r"_(\d{8})_(\d{6})$", n)
    return dict(run=n, date=(m.group(1) if m else ""), start=(m.group(2) if m else ""),
                replay=os.path.exists(os.path.join(d, "replay.log")),
                has_bag=os.path.isdir(os.path.join(d, "bag")))


def write(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"{os.path.relpath(path, ROOT)}: {len(rows)} 列")


def main() -> None:
    nav, boot, ev = [], [], []
    for d in sorted(glob.glob(os.path.join(REAL, "*/"))):
        info = run_info(d)
        rel = os.path.relpath(d, ROOT)
        # 1. Nav2 目標
        f = os.path.join(d, "nav2.log")
        if os.path.exists(f):
            begins, ok, fail, can = [], 0, 0, 0
            for l in open(f, errors="ignore"):
                m = re.search(r"\[(\d{10}\.\d+)\] \[bt_navigator\]: Begin navigating from current location \(([^)]*)\) to \(([^)]*)\)", l)
                if m:
                    begins.append(m.group(3))
                elif "bt_navigator]: Goal succeeded" in l:
                    ok += 1
                elif "bt_navigator]: Goal failed" in l:
                    fail += 1
                elif "bt_navigator]: Goal canceled" in l:
                    can += 1
            g = os.path.join(d, "goals_log.json")
            ug = [x.get("status") for x in json.load(open(g)).get("results", [])] if os.path.exists(g) else None
            if begins or ok or fail or can:
                nav.append(dict(**info, nav2_begin_events=len(begins), nav2_distinct_targets=len(set(begins)), nav2_succeeded=ok,
                                nav2_failed=fail, nav2_canceled=can,
                                has_explore_log=os.path.exists(os.path.join(d, "explore.log")),
                                user_goals_log_statuses="" if ug is None else "|".join(map(str, ug)),
                                source=rel + "/nav2.log"))
        # 2. 開機定位
        b = os.path.join(d, "boot_localize.json")
        if os.path.exists(b):
            boot.append(dict(**info, boot_anchor_wall_s=json.load(open(b)).get("boot_anchor_wall_s"), source=rel + "/boot_localize.json"))
        # 3. vio_guard 事件
        v = os.path.join(d, "vio_guard.log")
        if os.path.exists(v):
            for l in open(v, errors="ignore"):
                m = LINE.match(l.strip())
                if not m:
                    continue
                lvl, ts, msg = m.group(1), float(m.group(2)), m.group(3)
                for kind, rx in EVC:
                    mm = rx.search(msg)
                    if mm:
                        ev.append(dict(run=info["run"], replay=info["replay"], epoch_s=ts, local_time=lt(ts), level=lvl,
                                       event=kind, count_in_msg=mm.groups()[-1] if mm.groups() else "", message=msg[:200]))
                        break
    write(os.path.join(RD, "real_robot_demo", "real_nav_goals_by_run.csv"), nav)
    write(os.path.join(RD, "real_robot_demo", "boot_localize_by_run.csv"), boot)
    write(os.path.join(RD, "failure_analysis", "vio_guard_events_all_runs.csv"), ev)


if __name__ == "__main__":
    sys.exit(main())
