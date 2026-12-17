"""畫系統資料流圖與操作流程圖（內容依 scripts/run_real.sh、hw/launcher.py、nav/launch/nav.launch.py）。

  pixi run python tools/make_system_diagrams.py      # 輸出到 report_assets/7_diagrams/
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "report_assets" / "7_diagrams"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
font_manager.fontManager.addfont(FONT)
plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()

CAR, BRIDGE, SLAM, MAP, SAFE, UI = "#ffe0b2", "#eeeeee", "#bbdefb", "#c8e6c9", "#ffcdd2", "#e1bee7"


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def box(ax, x, y, title, body, color, w=2.7, h=1.2):
    """(x, y) 是中心。"""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                fc=color, ec="#444444", lw=1.2, zorder=3))
    ax.text(x, y + (0.22 if body else 0), title, ha="center", va="center", fontsize=12.5, weight="bold", zorder=4)
    if body:
        ax.text(x, y - 0.24, body, ha="center", va="center", fontsize=9.5, linespacing=1.3, zorder=4)


def arrow(ax, points, label="", at=None, color="#333333", dashed=False):
    """沿 points 畫折線，最後一段加箭頭；label 放在 at。"""
    style = (0, (4, 3)) if dashed else "-"
    xs, ys = zip(*points[:-1])
    if len(points) > 2:
        ax.plot(xs, ys, color=color, lw=1.4, ls=style, zorder=1)
    ax.annotate("", xy=points[-1], xytext=points[-2], zorder=2,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4, ls=style, shrinkA=0, shrinkB=0))
    if label:
        ax.text(*at, label, ha="center", va="center", fontsize=9, color=color, zorder=5,
                bbox=dict(fc="white", ec="none", pad=1))


def dataflow():
    fig, ax = canvas(18, 11)
    ax.text(9, 10.65, "實車系統資料流", ha="center", fontsize=18, weight="bold")

    box(ax, 1.6, 8.6, "手機（車上）", "iPhone 14 Plus\n網頁傳相機畫面", CAR)
    box(ax, 1.6, 5.2, "ESP32（車上）", "MPU6050 IMU\nL298N → 左右馬達", CAR)
    box(ax, 5.1, 8.6, "phone_bridge", "HTTPS / WebSocket\n→ ROS 2 影像", BRIDGE)
    box(ax, 5.1, 5.2, "esp32_bridge", "IMU 換時間與軸向\n速度 → 馬達 duty", BRIDGE)

    box(ax, 8.9, 7.0, "地板視覺里程", "floor_odom\n地板特徵 → 車速", SLAM)
    box(ax, 8.9, 5.2, "OpenVINS", "視覺慣性里程計\n影像 + IMU + 車速", SLAM)
    box(ax, 12.6, 5.2, "slam_tf_bridge", "車子位置\nTF：map → base_link", SLAM)
    box(ax, 12.6, 7.0, "relocalizer", "迴環修正、開機定位\n輸入：影像、深度、位置", SLAM)

    box(ax, 12.6, 9.2, "live_depth_node", "DA3 單目深度（GPU）", MAP)
    box(ax, 16.2, 9.2, "live_mapper", "深度 + 位置\n→ 佔據格地圖", MAP)
    box(ax, 16.2, 5.2, "Nav2", "路徑規劃、路徑跟隨\n碰撞監控", MAP)

    box(ax, 8.9, 2.2, "vio_guard", "指令最後一關\nVIO 異常就停車", SAFE, w=3.4)
    box(ax, 1.6, 2.2, "遙控網頁 / 啟動頁", "搖桿、點目標、看地圖\nteleop_web、launcher", UI, w=2.9)
    box(ax, 5.1, 0.8, "看畫面自動駕駛", "ResNet18 + 深度安全層\n按了才開", UI, w=3.0)

    arrow(ax, [(2.95, 8.6), (3.75, 8.6)], "影像", (3.35, 8.85))
    arrow(ax, [(2.95, 5.4), (3.75, 5.4)], "IMU", (3.35, 5.65))
    arrow(ax, [(3.75, 5.0), (2.95, 5.0)], "馬達", (3.35, 4.75))
    # 影像：往深度、地板里程、OpenVINS
    arrow(ax, [(6.45, 9.0), (11.25, 9.0)], "影像", (8.9, 9.0))
    arrow(ax, [(6.45, 8.6), (7.0, 8.6), (7.0, 7.0), (7.55, 7.0)], "影像", (7.0, 7.8))
    arrow(ax, [(7.0, 7.0), (7.0, 5.5), (7.55, 5.5)])
    arrow(ax, [(6.45, 5.0), (7.55, 5.0)], "IMU", (7.0, 4.75))
    arrow(ax, [(8.9, 6.4), (8.9, 5.8)], "車速", (8.9, 6.1))
    arrow(ax, [(10.25, 5.2), (11.25, 5.2)], "位置", (10.75, 5.45))
    arrow(ax, [(12.6, 6.4), (12.6, 5.8)], "修正量、錨點", (12.6, 6.1))
    arrow(ax, [(13.95, 9.2), (14.85, 9.2)], "深度", (14.4, 9.45))
    arrow(ax, [(13.95, 5.5), (14.4, 5.5), (14.4, 8.8), (14.85, 8.8)], "TF", (14.4, 7.5))
    arrow(ax, [(16.2, 8.6), (16.2, 5.8)], "地圖、障礙點雲", (16.2, 7.2))
    arrow(ax, [(13.95, 5.0), (14.85, 5.0)], "TF、里程", (14.4, 4.7))
    # 指令鏈
    arrow(ax, [(16.2, 4.6), (16.2, 2.4), (10.6, 2.4)], "Nav2 指令（/cmd_vel_safe）", (13.6, 2.4), color="#c62828")
    arrow(ax, [(3.05, 2.2), (7.2, 2.2)], "遙控指令（/cmd_vel_teleop）", (5.1, 2.2), color="#c62828")
    arrow(ax, [(6.6, 0.8), (8.0, 0.8), (8.0, 1.6)], "/cmd_vel_teleop", (7.2, 0.8), color="#c62828")
    arrow(ax, [(8.3, 2.8), (8.3, 3.6), (5.6, 3.6), (5.6, 4.6)], "放行的指令（/cmd_vel）", (6.9, 3.6), color="#c62828")
    arrow(ax, [(9.6, 4.6), (9.6, 2.8)], "速度、是否正常", (9.6, 3.9), dashed=True)
    arrow(ax, [(10.6, 1.9), (11.3, 1.9), (11.3, 4.2), (9.9, 4.2), (9.9, 4.6)], "原地轉 / 靜止提示、重新初始化", (12.65, 3.4), dashed=True)

    ax.text(17.8, 0.35, "紅線：控制指令　虛線：監控　橘：車上硬體　藍：定位　綠：建圖與導航",
            ha="right", fontsize=10, color="#555555")
    fig.savefig(OUT / "system_dataflow.png", dpi=170)


def workflow():
    fig, ax = canvas(12, 14)
    ax.text(6, 13.6, "操作流程（網頁啟動）", ha="center", fontsize=18, weight="bold")
    b = dict(w=4.0, h=1.0)
    box(ax, 6, 12.6, "啟動頁選擇地圖", "建新地圖，或載入舊地圖", UI, **b)
    box(ax, 6, 11.0, "手機、ESP32 連線", "檢查影像與 IMU 有沒有到", BRIDGE, **b)
    box(ax, 6, 9.4, "車子靜止", "VIO 初始化", SLAM, **b)
    arrow(ax, [(6, 12.1), (6, 11.5)])
    arrow(ax, [(6, 10.5), (6, 9.9)])

    box(ax, 3.2, 7.6, "建圖圈", "搖桿或看畫面自動駕駛繞一圈\n按「建圖圈完成」", MAP, **b)
    box(ax, 3.2, 5.9, "迴環修正", "修正整圈漂移、重建地圖", SLAM, **b)
    box(ax, 3.2, 4.2, "確認地圖", "可按「自動補掃」多次\n按「完成地圖」", MAP, **b)
    box(ax, 8.8, 7.6, "載入地圖包", "關鍵幀 + 佔據格地圖", MAP, **b)
    box(ax, 8.8, 5.9, "開機定位", "慢速遙控，直到認出位置", SLAM, **b)
    arrow(ax, [(6, 8.9), (6, 8.6), (3.2, 8.6), (3.2, 8.1)], "新地圖", (4.3, 8.6))
    arrow(ax, [(6, 8.6), (8.8, 8.6), (8.8, 8.1)], "舊地圖", (7.7, 8.6))
    arrow(ax, [(3.2, 7.1), (3.2, 6.4)])
    arrow(ax, [(3.2, 5.4), (3.2, 4.7)])
    arrow(ax, [(8.8, 7.1), (8.8, 6.4)])

    box(ax, 6, 2.4, "導航", "在地圖上點目標 → Nav2 開過去", MAP, **b)
    arrow(ax, [(3.2, 3.7), (3.2, 2.4), (4.0, 2.4)])
    arrow(ax, [(8.8, 5.4), (8.8, 2.4), (8.0, 2.4)])

    box(ax, 6, 0.7, "任何階段：VIO 異常或感測資料停住", "停車等待，恢復後才接受指令", SAFE, w=6.0, h=1.0)

    fig.savefig(OUT / "system_workflow.png", dpi=170)


def slide():
    """簡報用（16:9）：只留五個步驟和一條安全監控。"""
    fig, ax = canvas(16, 9)
    ax.text(8, 8.1, "系統流程", ha="center", fontsize=34, weight="bold")
    steps = [("感測", "手機相機\nIMU", CAR), ("定位", "OpenVINS\n算出車子位置", SLAM),
             ("建圖", "DA3 估深度\n畫出障礙地圖", MAP), ("導航", "Nav2\n規劃路線", MAP),
             ("控制", "ESP32\n驅動馬達", CAR)]
    for i, (title, body, color) in enumerate(steps):
        x = 1.6 + i * 3.2
        ax.add_patch(FancyBboxPatch((x - 1.2, 3.9), 2.4, 2.6, boxstyle="round,pad=0,rounding_size=0.2",
                                    fc=color, ec="#444444", lw=1.5, zorder=3))
        ax.text(x, 5.8, title, ha="center", va="center", fontsize=30, weight="bold", zorder=4)
        ax.text(x, 4.7, body, ha="center", va="center", fontsize=17, linespacing=1.5, zorder=4)
        if i:
            ax.annotate("", xy=(x - 1.23, 5.2), xytext=(x - 1.97, 5.2),
                        arrowprops=dict(arrowstyle="-|>", lw=3, color="#333333", mutation_scale=24, shrinkA=0, shrinkB=0))
    ax.add_patch(FancyBboxPatch((3.6, 1.0), 8.8, 1.5, boxstyle="round,pad=0,rounding_size=0.2",
                                fc=SAFE, ec="#444444", lw=1.5, zorder=3))
    ax.text(8, 1.75, "安全監控：定位異常就停車", ha="center", va="center", fontsize=24, weight="bold", zorder=4)
    # 監控定位（虛線往下）、擋在控制指令前（往右上）
    arrow(ax, [(4.8, 3.9), (4.8, 2.5)], color="#c62828", dashed=True)
    arrow(ax, [(12.4, 1.75), (14.4, 1.75), (14.4, 3.9)], color="#c62828")
    fig.savefig(OUT / "system_slide.png", dpi=120)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    dataflow()
    workflow()
    slide()
    print(OUT)
