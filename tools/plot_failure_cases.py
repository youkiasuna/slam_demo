"""實車失敗案例圖（更新紀錄 128、144、145）：導航中止、相機斷線後位置發散、無線資料停頓、開機定位慢或沒通過。

  pixi run python tools/plot_failure_cases.py      # 輸出 report_assets/3_trajectory/real_failures.png
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.bag_utils import read_timed  # noqa: E402
from tools.plot_real_nav import FONT  # noqa: E402

REAL = ROOT / "outputs/real"
ABORT_RUN, GOAL_T, FAULT_T = "nav1216d_20261216_160639", 1797409287.30, 1797409289.40   # nav2.log、vio_guard.log
LOST_RUN = "nav1216e_20261216_162542"
STALL_RUN = "new_map_1217_1638_20261217_165909"
BOOT = [("1", "nav1216_20261216_153625", ""), ("2", "nav1216b_20261216_155821", "鏡頭用錯"),
        ("3", "nav1216c_20261216_160145", "鏡頭用錯"), ("4", "nav1216d_20261216_160639", ""),
        ("5", "nav1216e_20261216_162542", ""), ("6", "nav1216f_20261216_163504", ""),
        ("7", "nav1216g_20261216_165901", "")]
BLUE, GREEN, RED, GREY = "#1565c0", "#2e7d32", "#c62828", "#757575"


def abort_panel(ax) -> None:
    cmd, vio, floor = [], [], []
    for topic, t_ns, m in read_timed(REAL / ABORT_RUN / "bag", ["/cmd_vel", "/slam/odom", "/wheel/odom"]):
        t = t_ns * 1e-9 - GOAL_T
        if not -3 <= t <= 6:
            continue
        if topic == "/cmd_vel":
            cmd.append((t, m.linear.x))
        elif topic == "/slam/odom":
            vio.append((t, np.hypot(m.twist.twist.linear.x, m.twist.twist.linear.y)))
        else:
            floor.append((t, abs(m.twist.twist.linear.x)))
    for data, color, label in ((vio, RED, "定位（VIO）估的車速"), (floor, GREEN, "地板里程車速"), (cmd, BLUE, "指令車速")):
        ax.plot(*np.array(data).T, color=color, lw=2, label=label)
    ax.axvline(0, color=GREY, ls=":")
    ax.text(-2.9, 0.125, "車子靜止，定位就顯示約 0.08", fontsize=12, color=RED)
    ax.axvline(FAULT_T - GOAL_T, color="black", ls="--")
    ax.text(FAULT_T - GOAL_T + 0.15, 0.95, "判定失效、停車", transform=ax.get_xaxis_transform(), va="top", fontsize=12)
    ax.set_xlabel("送出目標後（秒）")
    ax.set_ylabel("m/s")
    ax.legend(fontsize=11, loc="upper left")
    ax.set_title("A　導航中止：定位車速和指令對不上", fontsize=16, loc="left")


def lost_panel(ax) -> None:
    cam, pose = [], []
    for topic, t_ns, m in read_timed(REAL / LOST_RUN / "bag", ["/camera/image_raw", "/slam/odom"]):
        if topic == "/camera/image_raw":
            cam.append(t_ns * 1e-9)
        else:
            pose.append((t_ns * 1e-9, m.pose.pose.position.x, m.pose.pose.position.y))
    pose = np.array(pose)
    t0, lost = cam[0], cam[-1] - cam[0]
    dist = np.hypot(pose[:, 1] - pose[0, 1], pose[:, 2] - pose[0, 2])
    t = pose[:, 0] - t0
    ax.plot(t, dist, color=RED, lw=2.5)
    ax.axvspan(lost, t[-1], color="#ffcdd2", alpha=0.6)
    ax.text(lost - 4, dist.max() * 0.8, f"第 {lost:.0f} 秒\n相機畫面停止", ha="right", fontsize=12)
    ax.text(t[-1], dist.max() * 1.02, f"{dist.max():.0f} m", ha="right", va="bottom", fontsize=13, color=RED)
    ax.set_xlim(0, t[-1] * 1.02)
    ax.set_ylim(0, dist.max() * 1.18)
    ax.set_xlabel("秒")
    ax.set_ylabel("估計位置離出發點（m）")
    ax.set_title("B　開機定位中相機斷線：位置飄走，沒有警告", fontsize=16, loc="left")


def stall_panel(ax) -> None:
    stamps = {"/imu/data": [], "/camera/image_raw": []}
    for topic, t_ns, _ in read_timed(REAL / STALL_RUN / "bag", list(stamps)):
        stamps[topic].append(t_ns * 1e-9)
    t0 = min(v[0] for v in stamps.values())
    for topic, color, label in (("/camera/image_raw", BLUE, "手機影像"), ("/imu/data", GREEN, "ESP32 IMU")):
        t = np.array(stamps[topic]) - t0
        sel = (t[1:] > 270) & (t[1:] < 310)
        ax.vlines(t[1:][sel], 0, np.diff(t)[sel], color=color, lw=3 if "camera" in topic else 1.5, label=label)
    ax.text(293.4, 3.0, "約 3.3 秒沒有資料\n（之後一次到達）", ha="right", fontsize=12)
    ax.set_ylim(0, 3.8)
    ax.set_xlabel("秒")
    ax.set_ylabel("和上一筆資料的間隔（秒）")
    ax.legend(fontsize=11)
    ax.set_title("C　無線停頓：兩個裝置的資料同時晚到", fontsize=16, loc="left")


def boot_panel(ax) -> None:
    for i, (name, run, note) in enumerate(BOOT):
        f = REAL / run / "boot_localize.json"
        sec = json.loads(f.read_text())["boot_anchor_wall_s"] if f.is_file() else None
        if sec is None:
            ax.text(i, 12, "沒有\n認出", ha="center", va="bottom", fontsize=13, color=RED, weight="bold")
        else:
            ax.bar(i, sec, color=GREY if note else BLUE, width=0.65)
            ax.text(i, sec + 6, f"{sec} 秒" + (f"\n{note}" if note else ""), ha="center", va="bottom", fontsize=11)
    ax.set_xticks(range(len(BOOT)), [f"第 {b[0]} 輪" for b in BOOT])
    ax.set_ylim(0, 450)
    ax.set_ylabel("開機認出位置花的時間（秒）")
    ax.set_title("D　開機定位：很慢，或被深度核對擋下", fontsize=16, loc="left")


def main() -> None:
    font_manager.fontManager.addfont(FONT)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
    fig, axes = plt.subplots(2, 2, figsize=(16, 9))
    for panel, ax in zip((abort_panel, lost_panel, stall_panel, boot_panel), axes.flat):
        panel(ax)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("實車遇到的四種失敗", fontsize=25, weight="bold")
    fig.tight_layout(h_pad=2.0, w_pad=3.0)
    out = ROOT / "report_assets/3_trajectory/real_failures.png"
    fig.savefig(out, dpi=120)
    print(out)


if __name__ == "__main__":
    main()
