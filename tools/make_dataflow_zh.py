"""實車系統資料流（中文版，放報告用）：車上 → WiFi → 實驗室電腦，照程式實際的節點與主題畫。

節點與連線（和 tools/make_system_diagrams.py 的舊版相同，來源是程式）：
- phone_bridge（hw/）：手機網頁用 WebSocket 傳影像 → ROS 2 影像；esp32_bridge：UDP 收 IMU、把 /cmd_vel 換成左右輪 duty 送回。
- 影像 → live_depth_node（DA3）、地板視覺里程 floor_odom（車速 → OpenVINS）、OpenVINS；IMU → OpenVINS。
- OpenVINS 位置 → slam_tf_bridge；relocalizer（輸入影像、深度、位置，比對地圖包關鍵幀）發 /reloc/correction、/reloc/anchor → slam_tf_bridge。
- slam_tf_bridge 發 TF（map → base_link）給 live_mapper 與 Nav2；live_mapper（深度＋TF）→ /map 與障礙點雲 → Nav2。
- Nav2 → /cmd_vel_safe → vio_guard（nav/vio_guard.py）→ /cmd_vel → esp32_bridge；遙控網頁與看畫面自動駕駛 → /cmd_vel_teleop → vio_guard。
- vio_guard 看 /slam/odom 判斷 VIO 是否正常（虛線），並送原地轉 / 靜止提示、重新初始化給 OpenVINS（虛線）。
數字：影像 15 Hz（實測 14.8）/ 延遲中位 56 ms、IMU 約 197 Hz / 32 ms、位置約 38 Hz、地圖 1 Hz、Nav2 指令 20 Hz
（更新紀錄 190，report_assets/12_env/measure_latency.py）；DA3 約 4.8 Hz（report_assets/12_env/make_timing.py）；
ESP32 300 ms 沒收到指令就停車（firmware/esp32_car/esp32_car.ino WATCHDOG_MS）；手機型號與 iPhone 14 Plus 見舊版資料流圖。
字型：中文微軟正黑體（沒有就用 Noto Sans CJK TC）、英數 Times New Roman（沒有就用 Liberation Serif）。

  pixi run python tools/make_dataflow_zh.py report_assets/7_diagrams/system_dataflow_zh.png
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from make_simple_figs import setup_fonts  # noqa: E402

INK, LINE, CMD = "#222222", "#4a4a4a", "#b23b3b"
C = {  # (填色, 邊框)
    "hw": ("#d6e6f5", "#3d6fa5"),
    "net": ("#ececec", "#8a8a8a"),
    "loc": ("#d7eed6", "#3f8a43"),
    "map": ("#fde4c9", "#c77724"),
    "safe": ("#f8d4d4", "#b23b3b"),
    "ui": ("#ece3f5", "#7a55a0"),
}
TS, SS, LS = 9.5, 7.6, 7.6     # 方塊標題、方塊副標、箭頭標籤（pt，圖寬 7.6 吋，放進報告約 0.88 倍）


def box(ax, x0, y0, x1, y1, title, sub="", kind="hw"):
    fc, ec = C[kind]
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.0, zorder=3))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if not sub:
        ax.text(cx, cy, title, ha="center", va="center", fontsize=TS, color=INK, zorder=4)
        return
    n = sub.count("\n") + 1
    th, sh = 0.27, 0.19                       # 標題、副標每行高（座標單位）
    t = cy + (th + n * sh) / 2
    ax.text(cx, t - th / 2, title, ha="center", va="center", fontsize=TS, color=INK, zorder=4)
    for i, line in enumerate(sub.split("\n")):
        ax.text(cx, t - th - sh * (i + 0.5), line, ha="center", va="center", fontsize=SS, color="#333333", zorder=4)


def arrow(ax, pts, label="", at=None, color=LINE, dashed=False, ha="center", bg=True):
    ls = (0, (3, 2)) if dashed else "-"
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=1.1, ls=ls, zorder=2, solid_capstyle="butt")
    ax.annotate("", xy=pts[-1], xytext=pts[-2], zorder=2,
                arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.25", color=color, lw=1.1, ls=ls,
                                shrinkA=0, shrinkB=0))
    if label:
        ax.text(*at, label, ha=ha, va="center", fontsize=LS, color=INK, zorder=5, linespacing=1.15,
                bbox=dict(fc="white", ec="none", pad=0.6) if bg else None)


def main() -> None:
    out = Path(sys.argv[1])
    setup_fonts()
    W, H = 10.4, 7.6
    fig, ax = plt.subplots(figsize=(7.6, 7.6 * H / W), dpi=300)
    ax.set_xlim(0, W)
    ax.set_ylim(-0.45, H - 0.45)
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    top = 6.95

    # ---- 車上 ----
    ax.add_patch(FancyBboxPatch((0.1, 0.2), 1.95, top - 0.2, boxstyle="round,pad=0,rounding_size=0.12",
                                fc="#f4f8fc", ec=C["hw"][1], lw=0.9, zorder=1))
    ax.text(1.075, top - 0.25, "車上", ha="center", va="center", fontsize=11, color=INK)
    box(ax, 0.25, 5.55, 1.9, 6.3, "手機相機", "iPhone 14 Plus")
    box(ax, 0.25, 4.55, 1.9, 5.0, "MPU6050 IMU")
    box(ax, 0.25, 3.0, 1.9, 4.0, "ESP32")
    box(ax, 0.25, 1.75, 1.9, 2.2, "L298N 馬達驅動")
    box(ax, 0.25, 0.4, 1.9, 0.95, "4 個 TT 直流馬達")
    arrow(ax, [(1.075, 4.55), (1.075, 4.0)], "I2C", (1.4, 4.27))
    arrow(ax, [(1.075, 3.0), (1.075, 2.2)], "PWM", (1.4, 2.6))
    arrow(ax, [(1.075, 1.75), (1.075, 0.95)], "驅動", (1.4, 1.35))

    # ---- WiFi ----
    ax.add_patch(Ellipse((3.05, 3.45), 2.0, 5.9, fc=C["net"][0], ec=C["net"][1], lw=0.9, ls=(0, (4, 3)), zorder=0))
    ax.text(3.05, top - 0.25, "WiFi", ha="center", va="center", fontsize=11, color="#555555")
    arrow(ax, [(1.9, 5.92), (4.25, 5.92)], "影像｜WebSocket\n15 Hz｜延遲中位 56 ms", (3.05, 6.32))
    arrow(ax, [(1.9, 3.75), (4.25, 3.75)], "IMU｜UDP 成批送\n約 197 Hz｜延遲中位 32 ms", (3.05, 4.15))
    arrow(ax, [(4.25, 3.25), (1.9, 3.25)], "左右輪 duty｜UDP\n超過 300 ms 沒收到就停車", (3.05, 2.82), color=CMD)

    # ---- 實驗室電腦 ----
    ax.add_patch(FancyBboxPatch((4.05, 0.2), 6.25, top - 0.2, boxstyle="round,pad=0,rounding_size=0.12",
                                fc="#fbfbfb", ec="#555555", lw=0.9, zorder=1))
    ax.text(7.175, top - 0.25, "實驗室電腦（RTX 3090、Ubuntu 24.04、ROS 2 Jazzy）", ha="center", va="center",
            fontsize=11, color=INK)
    # 第 1 欄：橋接
    box(ax, 4.25, 5.6, 5.45, 6.25, "phone_bridge", "收手機影像", "net")
    box(ax, 4.25, 3.0, 5.45, 4.05, "esp32_bridge", "IMU 對時、轉軸向\n指令 → duty", "net")
    # 第 2 欄：感知與定位
    box(ax, 5.85, 5.65, 7.3, 6.25, "live_depth_node", "DA3 單目深度", "map")
    box(ax, 5.85, 4.65, 7.3, 5.25, "地板視覺里程", "floor_odom", "loc")
    box(ax, 5.85, 3.35, 7.3, 4.1, "OpenVINS", "視覺慣性里程計", "loc")
    box(ax, 5.85, 1.85, 7.3, 2.5, "vio_guard", "指令最後一關", "safe")
    # 第 3 欄：定位整合、建圖、導航
    box(ax, 8.1, 5.65, 9.6, 6.25, "live_mapper", "佔據格建圖", "map")
    box(ax, 8.5, 4.5, 9.6, 5.35, "relocalizer", "迴環修正\n開機定位", "loc")
    box(ax, 8.1, 3.35, 9.6, 4.1, "slam_tf_bridge", "車子位置（TF）", "loc")
    box(ax, 8.1, 1.65, 9.6, 2.7, "Nav2", "A* 全域路徑\nRPP 路徑跟隨\n碰撞監控", "map")
    # 底列：操作
    box(ax, 4.25, 0.4, 5.75, 1.05, "看畫面自動駕駛", "按了才開", "ui")
    box(ax, 8.1, 0.4, 9.6, 1.05, "遙控網頁／啟動頁", "搖桿、點目標", "ui")

    # 影像：深度、地板里程、OpenVINS
    arrow(ax, [(5.45, 5.92), (5.85, 5.92)])
    ax.plot([5.62, 5.62], [5.92, 3.9], color=LINE, lw=1.1, zorder=2)
    arrow(ax, [(5.62, 4.95), (5.85, 4.95)])
    arrow(ax, [(5.62, 3.9), (5.85, 3.9)])
    ax.text(5.62, 5.45, "影像", ha="center", va="center", fontsize=LS, color=INK, zorder=5,
            bbox=dict(fc="white", ec="none", pad=0.6))
    # IMU
    arrow(ax, [(5.45, 3.55), (5.85, 3.55)], "IMU", (5.65, 3.38))
    # 車速
    arrow(ax, [(6.575, 4.65), (6.575, 4.1)], "車速", (6.575, 4.38))
    # 深度 → 建圖
    arrow(ax, [(7.3, 5.95), (8.1, 5.95)], "深度 4.8 Hz", (7.7, 6.1), bg=False)
    # 位置 → slam_tf_bridge
    arrow(ax, [(7.3, 3.72), (8.1, 3.72)], "位置 38 Hz", (7.7, 3.87), bg=False)
    # relocalizer → slam_tf_bridge
    arrow(ax, [(9.05, 4.5), (9.05, 4.1)], "修正量、錨點", (9.05, 4.3))
    # TF → 建圖
    arrow(ax, [(8.3, 4.1), (8.3, 5.65)], "TF", (8.3, 4.88))
    # TF → Nav2
    arrow(ax, [(8.8, 3.35), (8.8, 2.7)], "TF", (8.8, 3.02))
    # 地圖 → Nav2（右側繞下）
    arrow(ax, [(9.6, 5.95), (9.95, 5.95), (9.95, 2.2), (9.6, 2.2)], "地圖 1 Hz\n障礙點雲", (9.95, 4.0))
    # 指令鏈
    arrow(ax, [(8.1, 2.18), (7.3, 2.18)], "指令 20 Hz", (7.7, 2.33), color=CMD, bg=False)
    arrow(ax, [(5.85, 2.18), (4.85, 2.18), (4.85, 3.0)], "放行的指令", (5.2, 2.18), color=CMD)
    arrow(ax, [(8.1, 0.72), (6.95, 0.72), (6.95, 1.85)], "遙控指令", (7.5, 0.72), color=CMD)
    arrow(ax, [(5.75, 0.72), (6.25, 0.72), (6.25, 1.85)], "", None, color=CMD)
    arrow(ax, [(9.3, 1.05), (9.3, 1.65)], "目標點", (9.3, 1.35))
    # 監控（虛線）
    arrow(ax, [(6.25, 3.35), (6.25, 2.5)], "速度、\n是否正常", (6.18, 2.93), dashed=True, bg=False, ha="right")
    arrow(ax, [(6.95, 2.5), (6.95, 3.35)], "提示、\n重新初始化", (7.02, 2.93), dashed=True, bg=False, ha="left")

    # 圖例
    items = [("hw", "車上硬體"), ("net", "網路與橋接"), ("loc", "定位"), ("map", "深度、建圖與導航"),
             ("safe", "安全"), ("ui", "操作介面")]
    x = 0.15
    for k, t in items:
        ax.add_patch(FancyBboxPatch((x, -0.32), 0.26, 0.16, boxstyle="round,pad=0,rounding_size=0.03",
                                    fc=C[k][0], ec=C[k][1], lw=0.8))
        ax.text(x + 0.34, -0.24, t, fontsize=LS, va="center", color=INK)
        x += 0.5 + 0.135 * len(t)
    ax.plot([x, x + 0.3], [-0.24, -0.24], color=CMD, lw=1.1)
    ax.text(x + 0.38, -0.24, "控制指令", fontsize=LS, va="center", color=INK)
    x += 0.5 + 0.135 * 4
    ax.plot([x, x + 0.3], [-0.24, -0.24], color=LINE, lw=1.1, ls=(0, (3, 2)))
    ax.text(x + 0.38, -0.24, "監控", fontsize=LS, va="center", color=INK)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    print(out)


if __name__ == "__main__":
    main()
