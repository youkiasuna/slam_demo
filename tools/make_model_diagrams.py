"""模型架構圖、訓練結果圖、程式狀態轉換圖（16:9，簡報與報告用）。

  pixi run python tools/make_model_diagrams.py      # 輸出到 report_assets/8_models/

訓練曲線讀 outputs/distill、outputs/policy 的紀錄；狀態依 drive/autopilot.py（RunGate）、
nav/vio_guard.py、scripts/run_real.sh（流程階段）。
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt

from make_system_diagrams import BRIDGE, CAR, MAP, SAFE, SLAM, UI, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report_assets" / "8_models"
RED, DARK = "#c62828", "#333333"


def canvas(title):
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    ax.text(8, 8.45, title, ha="center", va="center", fontsize=28, weight="bold")
    return fig, ax


def box(ax, x, y, title, body="", color=BRIDGE, w=2.8, h=1.3, ts=19, bs=14):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.18",
                                fc=color, ec="#444444", lw=1.4, zorder=3))
    ax.text(x, y + (h * 0.22 if body else 0), title, ha="center", va="center", fontsize=ts, weight="bold", zorder=4)
    if body:
        ax.text(x, y - h * 0.2, body, ha="center", va="center", fontsize=bs, linespacing=1.4, zorder=4)


def arrow(ax, pts, label="", at=None, color=DARK, dashed=False, fs=14):
    ls = (0, (4, 3)) if dashed else "-"
    if len(pts) > 2:
        xs, ys = zip(*pts[:-1])
        ax.plot(xs, ys, color=color, lw=1.8, ls=ls, zorder=1)
    ax.annotate("", xy=pts[-1], xytext=pts[-2], zorder=2, arrowprops=dict(
        arrowstyle="-|>", color=color, lw=1.8, ls=ls, mutation_scale=18, shrinkA=0, shrinkB=0))
    if label:
        ax.text(*at, label, ha="center", va="center", fontsize=fs, color=color, zorder=5, linespacing=1.3,
                bbox=dict(fc="white", ec="none", pad=2))


def save(fig, name):
    fig.savefig(OUT / name, dpi=120)
    plt.close(fig)


def arch_depth():
    fig, ax = canvas("深度模型：老師教學生（蒸餾）")
    ax.text(0.7, 7.3, "訓練", fontsize=20, weight="bold")
    box(ax, 2.0, 5.9, "錄影畫面", "模擬 + 實車", CAR)
    box(ax, 6.6, 6.8, "老師：DA3 Metric Large", "公尺深度（固定不訓練）", SLAM, w=4.4)
    box(ax, 6.6, 5.0, "學生：Depth-Anything-V2-Small", "DINOv2 編碼器 + 深度解碼頭\n輸入 392×294", MAP, w=4.4, h=1.5)
    box(ax, 12.4, 5.9, "損失：SILog", "學生和老師差多少\nλ = 0.85", SAFE, w=3.0, h=1.5)
    arrow(ax, [(3.4, 6.1), (3.9, 6.1), (3.9, 6.8), (4.4, 6.8)])
    arrow(ax, [(3.4, 5.7), (3.9, 5.7), (3.9, 5.0), (4.4, 5.0)])
    arrow(ax, [(8.8, 6.8), (10.2, 6.8), (10.2, 6.2), (10.9, 6.2)])
    arrow(ax, [(8.8, 5.0), (10.2, 5.0), (10.2, 5.6), (10.9, 5.6)])
    arrow(ax, [(12.4, 5.15), (12.4, 3.8), (6.6, 3.8), (6.6, 4.25)], "更新學生的權重", (9.5, 3.8), color=RED, dashed=True)
    ax.text(0.7, 2.6, "使用", fontsize=20, weight="bold")
    box(ax, 2.0, 1.5, "一張畫面", "", CAR)
    box(ax, 6.6, 1.5, "深度模型", "建圖用老師 DA3\n自動駕駛安全層用學生", MAP, w=4.4, h=1.5)
    box(ax, 12.4, 1.5, "每個點的距離", "畫地圖、擋住前方障礙", SLAM, w=3.6)
    arrow(ax, [(3.4, 1.5), (4.4, 1.5)])
    arrow(ax, [(8.8, 1.5), (10.6, 1.5)])
    save(fig, "arch_depth.png")


def arch_policy():
    fig, ax = canvas("看畫面自動駕駛：模型 + 安全層")
    box(ax, 1.7, 5.8, "車上畫面", "224×168", CAR, w=2.4)
    box(ax, 5.1, 5.8, "ResNet18", "ImageNet 預訓練\n最後一層改 3 類", MAP, w=2.8, h=1.5)
    box(ax, 8.6, 5.8, "左 / 直 / 右", "三類的機率", MAP, w=2.6)
    box(ax, 12.0, 5.8, "平滑 + 遲滯", "避免左右來回抖", BRIDGE, w=2.8)
    box(ax, 12.0, 2.9, "深度安全層", "前方太近就不准往前\n轉向較空的一側", SAFE, w=3.4, h=1.6)
    box(ax, 6.8, 2.9, "深度學生模型", "估左 / 中 / 右的距離", SLAM, w=3.2)
    box(ax, 12.0, 0.8, "速度指令", "往前 / 原地轉 / 停", CAR, w=3.0, h=1.1)
    arrow(ax, [(2.9, 5.8), (3.7, 5.8)])
    arrow(ax, [(6.5, 5.8), (7.3, 5.8)])
    arrow(ax, [(9.9, 5.8), (10.6, 5.8)])
    arrow(ax, [(1.7, 5.15), (1.7, 2.9), (5.2, 2.9)])
    arrow(ax, [(8.4, 2.9), (10.3, 2.9)], "距離", (9.35, 3.2))
    arrow(ax, [(12.0, 5.15), (12.0, 3.7)])
    arrow(ax, [(12.0, 2.1), (12.0, 1.35)])
    save(fig, "arch_policy.png")


def train_depth():
    h = json.load(open(ROOT / "outputs/distill/student_real/history.json"))["history"]
    fig = plt.figure(figsize=(16, 9))
    fig.suptitle("深度學生模型的訓練結果", fontsize=28, weight="bold", y=0.96)
    a = fig.add_axes([0.07, 0.17, 0.42, 0.66])
    a.plot([x["epoch"] for x in h], [x["val_absrel_vs_teacher"] for x in h], "o-", lw=3, color="#1565c0")
    a.set_title("和老師的差距（student_real，自動駕駛用）", fontsize=18)
    a.set_xlabel("訓練輪數", fontsize=16)
    a.set_ylabel("AbsRel（越小越像老師）", fontsize=16)
    a.set_ylim(0)
    b = fig.add_axes([0.58, 0.17, 0.38, 0.66])
    bars = b.bar(["老師\nDA3 Large", "學生\nV2-Small"], [0.095, 0.089], color=["#90a4ae", "#2e7d32"], width=0.6)
    b.bar_label(bars, ["0.095", "0.089"], fontsize=20, padding=4)
    b.set_title("和模擬真值比（只用模擬資料的版本）", fontsize=18)
    b.set_ylabel("AbsRel（越小越準）", fontsize=16)
    b.set_ylim(0, 0.115)
    for x in (a, b):
        x.tick_params(labelsize=15)
        x.spines[["top", "right"]].set_visible(False)
    fig.text(0.5, 0.04, "左圖的比較對象是老師，不是真實距離。右圖只在模擬測過；實車沒有真值。", ha="center", fontsize=15, color="#555555")
    save(fig, "train_depth.png")


def train_policy():
    m = json.load(open(ROOT / "outputs/policy/bc_v2/metrics.json"))
    h = m["history"]
    best = max(h, key=lambda x: x["balanced_accuracy"])
    fig = plt.figure(figsize=(16, 9))
    fig.suptitle("自動駕駛模型的訓練結果（bc_v2）", fontsize=28, weight="bold", y=0.96)
    a = fig.add_axes([0.06, 0.17, 0.27, 0.64])
    ep = [x["epoch"] for x in h]
    a.plot(ep, [x["balanced_accuracy"] for x in h], "o-", lw=3, color="#2e7d32", label="驗證平衡準確率")
    a.plot(ep, [x["train_loss"] for x in h], "s--", lw=2, color="#c62828", label="訓練損失")
    a.set_ylim(0, 1)
    a.set_xlabel("訓練輪數", fontsize=15)
    a.legend(fontsize=13, loc="center right")
    a.set_title(f"第 {best['epoch']} 輪最好：{best['balanced_accuracy']:.3f}", fontsize=17)
    b = fig.add_axes([0.40, 0.17, 0.25, 0.64])
    cm = best["confusion_true_rows"]
    norm = [[v / sum(r) for v in r] for r in cm]
    b.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            b.text(j, i, f"{norm[i][j]:.0%}\n{cm[i][j]} 張", ha="center", va="center", fontsize=14,
                   color="white" if norm[i][j] > 0.5 else "black")
    b.set_xticks(range(3), ["左", "直", "右"])
    b.set_yticks(range(3), ["左", "直", "右"])
    b.set_xlabel("模型判斷", fontsize=15)
    b.set_ylabel("人實際開的", fontsize=15)
    b.set_title("同一房間的驗證畫面", fontsize=17)
    c = fig.add_axes([0.74, 0.17, 0.23, 0.64])
    bars = c.bar(["同一房間", "換一天"], [0.817, 0.491], color=["#2e7d32", "#ef6c00"], width=0.6)
    c.bar_label(bars, ["0.817", "0.491"], fontsize=19, padding=4)
    c.axhline(1 / 3, color="#555555", ls="--")
    c.text(0.5, 0.35, "亂猜 0.33", ha="center", fontsize=13, color="#555555")
    c.set_ylim(0, 1)
    c.set_title("換一天的畫面就掉很多", fontsize=17)
    for x in (a, b, c):
        x.tick_params(labelsize=14)
    for x in (a, c):
        x.spines[["top", "right"]].set_visible(False)
    fig.text(0.5, 0.04, f"訓練 {m['train']} 張、驗證 {m['val']} 張。平衡準確率 = 三類各自答對率的平均。", ha="center", fontsize=15, color="#555555")
    save(fig, "train_policy.png")


def state_flow():
    fig, ax = canvas("狀態圖：整個操作流程")
    k = dict(w=2.5, h=1.2, ts=18, bs=12)
    box(ax, 1.5, 4.6, "等待連線", "starting", BRIDGE, **k)
    box(ax, 4.6, 6.8, "建圖", "mapping", MAP, **k)
    box(ax, 7.6, 6.8, "迴環修正", "loop_closing", SLAM, **k)
    box(ax, 10.6, 6.8, "啟動導航", "nav_starting", BRIDGE, **k)
    box(ax, 13.8, 6.8, "確認地圖", "review", MAP, **k)
    box(ax, 10.6, 4.3, "自動補掃", "exploring", MAP, **k)
    box(ax, 4.6, 1.6, "開機定位", "boot_localizing", SLAM, **k)
    box(ax, 7.6, 1.6, "啟動導航", "nav_starting", BRIDGE, **k)
    box(ax, 10.6, 1.6, "可以導航（舊地圖）", "navigating_loaded", CAR, w=2.8, h=1.2, ts=17, bs=12)
    box(ax, 14.2, 1.6, "可以導航", "navigating", CAR, **k)
    arrow(ax, [(1.5, 5.2), (1.5, 6.8), (3.35, 6.8)], "新地圖", (2.3, 6.8))
    arrow(ax, [(1.5, 4.0), (1.5, 1.6), (3.35, 1.6)], "舊地圖", (2.3, 1.6))
    arrow(ax, [(5.85, 6.8), (6.35, 6.8)])
    ax.text(6.1, 7.65, "按「建圖完成」", ha="center", fontsize=13)
    arrow(ax, [(8.85, 6.8), (9.35, 6.8)])
    arrow(ax, [(11.85, 6.8), (12.55, 6.8)])
    arrow(ax, [(13.0, 6.2), (13.0, 4.6), (11.85, 4.6)], "按自動補掃", (13.0, 5.5), fs=13)
    arrow(ax, [(11.85, 4.0), (13.5, 4.0), (13.5, 6.2)], "掃完 / 停止", (12.7, 4.0), fs=13)
    arrow(ax, [(14.6, 6.2), (14.6, 2.2)], "按\n「完成地圖」", (14.8, 3.3), fs=13)
    arrow(ax, [(5.85, 1.6), (6.35, 1.6)])
    ax.text(4.6, 0.65, "認出位置後往下一步", ha="center", fontsize=13)
    arrow(ax, [(8.85, 1.6), (9.2, 1.6)])
    arrow(ax, [(10.1, 2.2), (10.1, 3.7)], "按自動補掃", (9.2, 2.95), fs=13)
    arrow(ax, [(11.1, 3.7), (11.1, 2.2)], "掃完 / 停止", (12.0, 2.95), fs=13)
    save(fig, "state_flow.png")


def state_guard():
    fig, ax = canvas("狀態圖：安全監控（vio_guard）")
    box(ax, 3.4, 5.0, "正常（ok）", "轉發 Nav2 與遙控指令", MAP, w=4.0, h=1.7, ts=22, bs=15)
    box(ax, 12.4, 5.0, "恢復中（recovering）", "停車、重啟定位（開機定位不重啟）\n定位回來後只接受限速遙控", SAFE, w=4.8, h=1.9, ts=22, bs=15)
    arrow(ax, [(3.4, 5.85), (3.4, 6.9), (12.4, 6.9), (12.4, 5.95)],
          "定位中斷 / 速度和指令不符 / 載入地圖開機", (7.9, 6.9), color=RED, fs=16)
    arrow(ax, [(10.0, 5.0), (5.4, 5.0)], "重新認出位置", (7.8, 5.0), fs=16)
    arrow(ax, [(13.8, 4.05), (13.8, 3.2), (15.0, 3.2), (15.0, 4.6), (14.6, 4.6)], "太久沒認出\n重來一次", (14.4, 2.6))
    box(ax, 2.0, 1.6, "資料停住", "停車等待，不重啟", BRIDGE, w=3.0)
    box(ax, 6.2, 1.6, "卡住", "停車幾秒，不重啟", BRIDGE, w=3.0)
    arrow(ax, [(1.6, 4.15), (1.6, 2.25)], "感測資料\n沒來", (1.6, 3.2))
    arrow(ax, [(2.6, 2.25), (2.6, 4.15)], "資料回來", (2.6, 2.75), fs=13)
    arrow(ax, [(4.4, 4.15), (4.4, 3.3), (5.7, 3.3), (5.7, 2.25)], "指令在走\n車沒動", (5.0, 3.3))
    arrow(ax, [(6.7, 2.25), (6.7, 3.9), (5.0, 3.9), (5.0, 4.15)], "時間到", (6.7, 2.8), fs=13)
    ax.text(12.0, 1.3, "卡住的判斷需要地板里程或編碼器", ha="center", fontsize=14, color="#555555")
    save(fig, "state_guard.png")


def state_explore():
    """行駛中的判斷（drive/explore_plan.py、drive/wall_follow.py，164–167）。"""
    fig, ax = canvas("狀態圖：自動建圖的行駛邏輯")
    k = dict(w=3.9, h=1.45, ts=21, bs=14)
    box(ax, 7.6, 4.5, "沿左牆", "和左邊保持約 0.35 m", MAP, **k)
    box(ax, 2.3, 6.8, "原地右轉", "轉到前方空出來", SAFE, **k)
    box(ax, 2.3, 2.2, "原地左轉看左邊", "轉 85°", BRIDGE, **k)
    box(ax, 13.4, 6.8, "去灰色區域", "在地圖上規劃路徑", SLAM, **k)
    box(ax, 13.4, 4.5, "轉一圈掃描", "到定點後看四周", SLAM, **k)
    box(ax, 7.6, 1.2, "回出發點", "規劃路徑開回去", CAR, **k)
    box(ax, 13.4, 1.2, "掃描完成", "停車", CAR, **k)

    arrow(ax, [(6.3, 5.22), (6.3, 6.45), (4.25, 6.45)], "前方太近或太窄", (5.3, 5.85), color=RED)
    arrow(ax, [(4.25, 7.15), (7.3, 7.15), (7.3, 5.22)], "前方空了", (5.8, 7.4))
    arrow(ax, [(5.65, 4.2), (3.1, 4.2), (3.1, 2.93)], "左邊沒看過，或是沒走過的空地\n（寬度 ≥ 0.7 m、周圍 0.35 m 淨空）", (3.1, 3.7))
    arrow(ax, [(4.25, 2.2), (6.3, 2.2), (6.3, 3.78)], "轉完", (5.3, 2.4))
    arrow(ax, [(8.9, 5.22), (8.9, 6.8), (11.45, 6.8)], "繞回原處，或走 2 m\n地圖幾乎沒增加", (10.0, 6.1))
    arrow(ax, [(13.4, 6.08), (13.4, 5.23)], "到了", (13.4, 5.65))
    arrow(ax, [(11.45, 4.5), (9.55, 4.5)], "轉完", (10.5, 4.75))
    arrow(ax, [(15.35, 6.8), (15.7, 6.8), (15.7, 3.2), (9.2, 3.2), (9.2, 3.78)], "40 秒到不了", (12.4, 3.2), dashed=True)
    arrow(ax, [(7.6, 3.78), (7.6, 1.93)], "沒有灰色區域\n可去了", (7.6, 2.85))
    arrow(ax, [(9.55, 1.2), (11.45, 1.2)], "到了", (10.5, 1.45))
    ax.text(8, 7.9, "距離與門檻是初值，沒有量測依據；找灰色區域、避開窄處尚未完整實車驗證。", ha="center", fontsize=14, color="#555555")
    save(fig, "state_explore.png")


def state_autopilot():
    fig, ax = canvas("狀態圖：自動駕駛的開關")
    k = dict(w=3.6, h=1.6, ts=22, bs=15)
    box(ax, 2.6, 5.4, "待命（idle）", "不送指令", BRIDGE, **k)
    box(ax, 8.4, 5.4, "行駛中（running）", "照行駛邏輯送指令", MAP, **k)
    box(ax, 13.6, 5.4, "畫面中斷（stale）", "送 0，停著等", SAFE, **k)
    box(ax, 8.4, 1.8, "完成（done）", "停車", CAR, **k)
    arrow(ax, [(4.4, 5.9), (6.6, 5.9)], "按開始", (5.5, 6.2))
    arrow(ax, [(6.6, 4.9), (4.4, 4.9)], "按停車、推搖桿、\nVIO 失效、斷線", (5.5, 4.2))
    arrow(ax, [(10.2, 5.9), (11.8, 5.9)])
    ax.text(11.0, 6.5, "超過 0.5 秒\n沒有新畫面", ha="center", fontsize=14)
    arrow(ax, [(11.8, 4.9), (10.2, 4.9)])
    ax.text(11.0, 4.3, "畫面回來", ha="center", fontsize=14)
    arrow(ax, [(8.4, 4.6), (8.4, 2.6)], "掃描完成\n（只沿牆版本：繞完一圈）", (8.4, 3.6))
    arrow(ax, [(6.6, 1.8), (2.6, 1.8), (2.6, 4.6)], "關掉開關\n（要再開才能重新開始）", (4.3, 1.8))
    ax.text(13.6, 3.3, "畫面中斷時關掉開關\n也會回到待命", ha="center", fontsize=14, color="#555555")
    save(fig, "state_autopilot.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (arch_depth, arch_policy, train_depth, train_policy, state_flow, state_guard, state_autopilot, state_explore):
        f()
    print(OUT)
