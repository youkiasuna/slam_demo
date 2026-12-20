"""重算定位比較（更新紀錄 006、報告 3.4 節）：OpenVINS 與 ORB-SLAM3 各 9 次的成功次數、平均 ATE、可用比例。

資料：outputs/reports/slam_compare_20261023_183459.csv（outputs/ 不進 git；已複製到本資料夾）。
紀錄 006 沒有列出「哪 9 列」。這份腳本的選法是本次檢查反推的，數字與紀錄完全吻合，但不是紀錄原文：
  7 份錄影（strong、seed7、seed123、phone200、phone60、stopturn、無紋理 plain），主場景 strong 另外重複 2 次（r2、r3），共 9 次。
  排除早期調參的 seed42_chassis_imu200（含 v2、v3、A、B、C 變體）與 seed42_chassis_imu200_smooth。
成功的定義：ATE < 5 m（無紋理場景 OpenVINS 為 2218 m，視為發散）。
"""
import csv
import os
import statistics
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "report_evidence", "experiment_results", "vio_comparison")
SRC = os.path.join(OUT, "slam_compare_20261023_183459.csv")
RECS = ["seed42_chassis_imu200_smooth_strong", "seed7_chassis_imu200_smooth", "seed123_chassis_imu200_smooth",
        "seed42_phone_imu200_smooth", "seed42_phone_imu60_smooth", "seed42_chassis_imu200_stopturn",
        "seed42_chassis_imu200_smooth_plain"]
OV = {"openvins", "openvins_r2", "openvins_r3"}
ORB = {"orbslam3_rt", "orbslam3_r2_rt"}
ORB_FINAL = {"orbslam3_final", "orbslam3_r2_final"}


def rec_of(run: str) -> str:
    return run.rsplit("_2026", 1)[0]


def main() -> None:
    rows = list(csv.DictReader(open(SRC, encoding="utf-8")))
    sel = []
    for name, labels in (("OpenVINS", OV), ("ORB-SLAM3 即時位姿", ORB), ("ORB-SLAM3 最終軌跡", ORB_FINAL)):
        for r in rows:
            if r["label"] in labels and rec_of(r["run"]) in RECS:
                ate = float(r["ate_se3_m"])
                sel.append(dict(method=name, label=r["label"], recording=rec_of(r["run"]), run=r["run"], ate_se3_m=round(ate, 4),
                                success=int(ate < 5), availability=round(float(r["availability"]), 4), scale=round(float(r["scale"]), 3)))
    with open(os.path.join(OUT, "selected_runs.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sel[0]))
        w.writeheader()
        w.writerows(sel)
    # ORB-SLAM3 沒有輸出的嘗試：log 寫 "Map 0 has 0 KFs"（建不起地圖，沒有軌跡，CSV 不會有這幾列）
    fails = []
    for rec, logrel in (("seed7_chassis_imu200_smooth_20261023_172412", "run_orbslam3.log"),
                        ("seed42_chassis_imu200_smooth_plain_20261023_174415", "run_orbslam3.log"),
                        ("seed42_chassis_imu200_smooth_strong_20261023_170143", "slam/orbslam3_r3/orbslam3.log")):
        lp = os.path.join(ROOT, "outputs/runs", rec, logrel)
        txt = open(lp, errors="ignore").read() if os.path.exists(lp) else ""
        fails.append(dict(recording=rec_of(rec), log="outputs/runs/%s/%s" % (rec, logrel), zero_keyframes="0 KFs" in txt))
    with open(os.path.join(OUT, "orbslam3_failed_attempts.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fails[0]))
        w.writeheader()
        w.writerows(fails)
    nfail = sum(1 for x in fails if x["zero_keyframes"])
    lines = ["| 方法 | 成功/嘗試 | ATE 平均（範圍） | 可用比例 平均（最低） |", "|---|---|---|---|"]
    for name in ("OpenVINS", "ORB-SLAM3 即時位姿", "ORB-SLAM3 最終軌跡"):
        m = [s for s in sel if s["method"] == name]
        ok = [s for s in m if s["success"]]
        tried = len(m) + (nfail if name.startswith("ORB") else 0)
        lines.append(f"| {name} | {len(ok)}/{tried} | {statistics.mean(s['ate_se3_m'] for s in ok):.3f} m "
                     f"（{min(s['ate_se3_m'] for s in ok):.3f}–{max(s['ate_se3_m'] for s in ok):.3f}） | "
                     f"{statistics.mean(s['availability'] for s in ok):.2f}（{min(s['availability'] for s in ok):.2f}） |")
    txt = "\n".join(lines)
    open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    sys.exit(main())
