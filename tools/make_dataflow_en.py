"""實車系統資料流（英文版，16:9）：車上硬體 → WiFi → 實驗室電腦。

數字出處：
- 影像 15 Hz（實測 14.8）/ 延遲中位 56 ms、IMU 約 197 Hz / 延遲中位 32 ms（31.9）、定位約 38 Hz、地圖 1 Hz、
  Nav2 指令 20 Hz：更新紀錄 190（report_assets/12_env/measure_latency.py，nav1216d 錄影）。
- 單目深度約 4.8 Hz：report_assets/12_env/make_timing.py。
- ESP32 超過 300 ms 沒收到指令就停車：firmware/esp32_car/esp32_car.ino WATCHDOG_MS。
- 影像走 WebSocket（hw/phone_bridge）、IMU 每 10 筆打包成 UDP（韌體開頭註解）、MPU6050 走 I2C（韌體 I2C_SDA/SCL）。
- Nav2：nav/config/nav2_params.yaml（NavfnPlanner use_astar、RegulatedPurePursuitController、collision_monitor）。
- vio_guard 接在 Nav2 指令和 ESP32 之間：訂閱 /cmd_vel_safe、發布 /cmd_vel（nav/vio_guard.py），
  監看 /slam/odom 與地板視覺里程（scripts/run_real.sh 的 stall_topic）。
- relocalizer 發布 /reloc/correction、/reloc/anchor 修正位置（nav/relocalizer.py）。

  pixi run python tools/make_dataflow_en.py outputs/fig_review/src/dataflow_en.png
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Ellipse, FancyBboxPatch

SANS = "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"
SANS_B = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
INK, LINE = "#222222", "#4a4a4a"
C = {  # (填色, 邊框)
    "hw": ("#d6e6f5", "#3d6fa5"),
    "net": ("#ececec", "#8a8a8a"),
    "perc": ("#d7eed6", "#3f8a43"),
    "nav": ("#fde4c9", "#c77724"),
    "safe": ("#f8d4d4", "#b23b3b"),
    "ui": ("#ffffff", "#6b6b6b"),
}


def box(ax, x0, y0, x1, y1, title, sub="", kind="hw", fs=12.5, off=(0.13, -0.17)):
    fc, ec = C[kind]
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.12",
                                fc=fc, ec=ec, lw=1.4, zorder=3))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if sub:
        ax.text(cx, cy + off[0], title, ha="center", va="center", fontsize=fs, weight="bold", color=INK, zorder=4)
        ax.text(cx, cy + off[1], sub, ha="center", va="center", fontsize=fs - 2.5, color=INK, zorder=4)
    else:
        ax.text(cx, cy, title, ha="center", va="center", fontsize=fs, weight="bold", color=INK, zorder=4)


def arrow(ax, pts, label="", at=None, color=LINE, dashed=False, fs=10, lw=1.5, ha="center", bg=True):
    ls = (0, (4, 3)) if dashed else "-"
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=ls, zorder=2, solid_capstyle="butt")
    ax.annotate("", xy=pts[-1], xytext=pts[-2], zorder=2,
                arrowprops=dict(arrowstyle="-|>,head_length=0.7,head_width=0.32", color=color, lw=lw, ls=ls,
                                shrinkA=0, shrinkB=0))
    if label:
        ax.text(*at, label, ha=ha, va="center", fontsize=fs, color=INK, zorder=5,
                bbox=dict(fc="white", ec="none", pad=1.2) if bg else None)


def main() -> None:
    out = Path(sys.argv[1])
    for f in (SANS, SANS_B):
        font_manager.fontManager.addfont(f)
    plt.rcParams["font.family"] = "Liberation Sans"
    fig, ax = plt.subplots(figsize=(16, 9), dpi=150)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)

    # ---- 左：車上 ----
    ax.add_patch(FancyBboxPatch((0.2, 0.35), 3.0, 8.3, boxstyle="round,pad=0,rounding_size=0.2",
                                fc="#f4f8fc", ec=C["hw"][1], lw=1.2, zorder=1))
    ax.text(1.7, 8.38, "Robot car (onboard)", ha="center", va="center", fontsize=14, weight="bold", color=INK)
    box(ax, 0.45, 7.2, 2.95, 8.0, "iPhone camera")
    box(ax, 0.45, 5.75, 2.95, 6.45, "MPU6050 IMU")
    box(ax, 0.45, 3.35, 2.95, 5.15, "ESP32")
    box(ax, 0.45, 2.0, 2.95, 2.7, "L298N motor driver")
    box(ax, 0.45, 0.65, 2.95, 1.35, "4 x TT DC motors")
    arrow(ax, [(1.7, 5.75), (1.7, 5.15)], "I2C", (2.05, 5.45), fs=9.5)
    arrow(ax, [(1.7, 3.35), (1.7, 2.7)], "PWM duty", (2.25, 3.02), fs=9.5)
    arrow(ax, [(1.7, 2.0), (1.7, 1.35)], "motor power", (2.35, 1.67), fs=9.5)

    # ---- 中：WiFi ----
    ax.add_patch(Ellipse((5.55, 5.6), 4.2, 6.2, fc=C["net"][0], ec=C["net"][1], lw=1.2, ls=(0, (5, 3)), zorder=0))
    ax.text(5.55, 8.38, "WiFi", ha="center", va="center", fontsize=15, weight="bold", color="#555555")
    ax.plot([2.95, 8.25], [7.6, 7.6], color=LINE, lw=1.5, zorder=2)
    ax.text(5.55, 7.85, "Images  |  WebSocket  |  15 Hz  |  median latency 56 ms", ha="center", va="center", fontsize=9.5, color=INK, zorder=5, bbox=dict(fc="white", ec="none", pad=1.2))
    arrow(ax, [(2.95, 4.9), (8.6, 4.9)], "IMU data  |  UDP batches  |  ~197 Hz  |  median latency 32 ms", (5.55, 5.15), fs=9.5)
    arrow(ax, [(8.6, 3.6), (2.95, 3.6)], "Velocity commands  |  ESP32 stops if no packet for 300 ms", (5.55, 3.85),
          color="#b23b3b", fs=9.5)

    # ---- 右：實驗室電腦 ----
    ax.add_patch(FancyBboxPatch((7.95, 0.35), 7.85, 8.3, boxstyle="round,pad=0,rounding_size=0.2",
                                fc="#fbfbfb", ec="#555555", lw=1.4, zorder=1))
    ax.text(8.15, 8.38, "Lab workstation (RTX 3090, Ubuntu 24.04, ROS 2 Jazzy)", ha="left", va="center",
            fontsize=14, weight="bold", color=INK)
    box(ax, 11.5, 7.25, 13.75, 7.95, "relocalizer", "", "safe")
    box(ax, 8.6, 6.1, 10.95, 6.9, "Depth Anything 3", "depth node", "perc")
    box(ax, 8.6, 4.55, 10.95, 5.6, "OpenVINS", "visual-inertial odometry", "perc")
    box(ax, 8.6, 3.15, 10.95, 3.95, "vio_guard", "stop on anomaly", "safe")
    box(ax, 8.6, 1.3, 10.95, 2.0, "Floor-texture", "odometry", "perc", fs=11.5)
    box(ax, 11.5, 4.9, 13.75, 5.9, "Grid mapping", "", "nav")
    box(ax, 13.95, 2.85, 15.68, 4.45, "Nav2", "NavFn planner\nRegulated Pure Pursuit\nCollision Monitor", "nav", fs=13, off=(0.5, -0.2))
    box(ax, 14.05, 7.25, 15.6, 7.95, "Web interface", "", "ui", fs=11.5)
    box(ax, 13.95, 5.75, 15.15, 6.55, "Map package", "saved keyframes", "nav", fs=11.5)

    # 影像分支
    ax.plot([8.25, 8.25], [7.6, 5.3], color=LINE, lw=1.5, zorder=2)
    arrow(ax, [(8.25, 7.6), (11.5, 7.6)], "images", (10.0, 7.6), fs=9.5)
    arrow(ax, [(8.25, 6.5), (8.6, 6.5)])
    arrow(ax, [(8.25, 5.3), (8.6, 5.3)])
    # 深度 → 建圖
    arrow(ax, [(10.95, 6.5), (12.9, 6.5), (12.9, 5.9)], "Depth ~4.8 Hz", (11.95, 6.5), fs=9.5)
    # 位置 → 建圖、Nav2
    arrow(ax, [(10.95, 5.15), (11.5, 5.15)])
    arrow(ax, [(11.25, 5.15), (11.25, 4.25), (13.95, 4.25)], "Pose ~38 Hz", (12.6, 4.25), fs=9.5)
    # 位置 → vio_guard（監看）
    arrow(ax, [(9.4, 4.55), (9.4, 3.95)], "pose", (9.75, 4.25), dashed=True, fs=9.5)
    # 地板里程 → vio_guard（監看）
    arrow(ax, [(9.4, 2.0), (9.4, 3.15)], "floor odometry", (9.4, 2.58), dashed=True, fs=9.5)
    # 地圖包 → relocalizer
    arrow(ax, [(14.55, 6.55), (14.55, 6.9), (13.4, 6.9), (13.4, 7.25)], "keyframes", (14.0, 6.9), fs=9.5)
    # relocalizer → 位置（重新錨定）
    arrow(ax, [(11.8, 7.25), (11.8, 6.95), (11.15, 6.95), (11.15, 5.45), (10.95, 5.45)], "re-anchor pose",
          (11.25, 6.2), color="#b23b3b", dashed=True, fs=9.5, ha="left")
    # 建圖 → Nav2
    arrow(ax, [(13.75, 5.4), (14.55, 5.4), (14.55, 4.45)], "", None)
    ax.text(13.0, 4.62, "Occupancy grid map (published 1 Hz)\n+ obstacle point cloud", ha="center", va="center",
            fontsize=9.5, color=INK, zorder=5, bbox=dict(fc="white", ec="none", pad=1.2))
    # 網頁 → Nav2
    arrow(ax, [(15.4, 7.25), (15.4, 4.45)], "goal point", (15.4, 5.15), fs=9.5)
    # Nav2 → vio_guard → ESP32
    arrow(ax, [(14.8, 2.85), (14.8, 2.5), (10.4, 2.5), (10.4, 3.15)], "Velocity commands, control loop 20 Hz",
          (12.6, 2.5), color="#b23b3b", fs=9.5)

    # 圖例
    items = [("hw", "Onboard hardware"), ("net", "Network link"), ("perc", "Perception models"),
             ("nav", "Mapping and navigation"), ("safe", "Safety modules")]
    lx, ly = 11.45, 2.05
    ax.text(lx, ly + 0.05, "Legend", fontsize=10.5, weight="bold", color=INK, va="center")
    for i, (k, t) in enumerate(items):
        x = lx + (i % 2) * 2.2
        y = ly - 0.38 - (i // 2) * 0.36
        ax.add_patch(FancyBboxPatch((x, y - 0.11), 0.36, 0.22, boxstyle="round,pad=0,rounding_size=0.04",
                                    fc=C[k][0], ec=C[k][1], lw=1.1))
        ax.text(x + 0.48, y, t, fontsize=9.5, va="center", color=INK)
    x = lx + 2.2
    y = ly - 0.38 - 2 * 0.36
    ax.plot([x, x + 0.36], [y, y], color="#b23b3b", lw=1.5)
    ax.text(x + 0.48, y, "Velocity commands", fontsize=9.5, va="center", color=INK)
    ax.plot([x, x + 0.36], [y - 0.36, y - 0.36], color=LINE, lw=1.5, ls=(0, (4, 3)))
    ax.text(x + 0.48, y - 0.36, "Monitoring", fontsize=9.5, va="center", color=INK)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
