"""流程解析圖（更新紀錄 174）：

  A  一次實車建圖的時間軸流程（畫面 → 深度 → VIO 軌跡 → 地圖，迴環修正）
  B  修正後地圖：時間上色軌跡、地點圖釘對照車上畫面、迴環修正前後放大
  C  各操作模式下哪些模組在運作（依程式核對，見 MODES 的註解）
  D  定位方法：每幀耗時 vs ATE（模擬，紀錄 058）

資料：12-08 實車建圖圈 outputs/real/full093_20261208_174459（lap_records.npz 存了每張深度、位姿與迴環修正量）。
修正前 / 後的地圖用 nav/live_mapper.py 的 replay_records、clear_driven_path 重建（和車上迴環修正時的做法相同）。

  pixi run python tools/plot_process_figs.py      # 輸出 report_assets/10_process/
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import ConnectionPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mapping.occupancy import GridSpec, MapperParams, OccupancyMapper  # noqa: E402
from nav.live_mapper import clear_driven_path, replay_records  # noqa: E402
from nav.posegraph import correction_matrix2, interpolate_corrections  # noqa: E402
from tools.bag_utils import read_timed  # noqa: E402
from tools.plot_real_nav import FONT  # noqa: E402

RUN = ROOT / "outputs/real/full093_20261208_174459"
PKG = ROOT / "outputs/day_1208/mappkg_full093/map.npz"
OUT = ROOT / "report_assets/10_process"
CACHE = ROOT / "outputs/process_figs"
MAX_RANGE = 1.5          # scripts/run_real.sh 的 MAP_MAX_RANGE 預設
ROBOT_RADIUS, PATH_CLEAR = 0.2, 0.10   # live_mapper 的 robot_radius、path_clear_radius 預設
LOOP_FIRST, LOOP_START, LOOP_DONE = 1796723680.508, 1796723836.706, 1796723838.898   # reloc.log 第 23、44、45 行

BLUE, ORANGE, GREEN, RED, GREY, NAVY = "#2878d6", "#eb6834", "#2e7d32", "#c62828", "#757575", "#1f2f7a"
POSE_C, DEPTH_C, MAP_C, EVENT_C = BLUE, ORANGE, "#5f6b7a", RED


def setup_font() -> None:
    font_manager.fontManager.addfont(FONT)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=FONT).get_name(), "font.size": 13,
                         "axes.unicode_minus": False})


# ---------------- 資料 ----------------
def load_lap():
    z = np.load(RUN / "lap_records.npz")
    loop = json.loads(str(z["loop"]))
    nodes = np.array(loop["keyframes"], float)
    nodes = nodes[np.argsort(nodes[:, 0])]
    corr = lambda _d, t: correction_matrix2(interpolate_corrections(nodes[:, 0], nodes[:, 1:], t))
    recs = list(zip(z["depth"], z["t_map_cam"], z["xy"], z["dist"], z["stamps"]))
    return recs, tuple(z["intrinsics"]), corr, loop


def new_mapper() -> OccupancyMapper:
    m = np.load(PKG)
    spec = GridSpec(float(m["resolution"]), tuple(m["origin_xy"]), tuple(int(v) for v in m["size_xy"]))
    return OccupancyMapper(spec, MapperParams(max_range=MAX_RANGE))


def build_maps(recs, intr, corr, snap_times):
    """修正前（含指定時刻的快照）與修正後的地圖。"""
    before, snaps = new_mapper(), {}
    for k, r in enumerate(recs):
        replay_records(before, [r], intr, ROBOT_RADIUS)
        for t in snap_times:
            if t not in snaps and (k + 1 == len(recs) or recs[k + 1][4] > t):
                if r[4] <= t:
                    snaps[t] = before.grid().copy()
    clear_driven_path(before, recs, PATH_CLEAR)
    after = new_mapper()
    replay_records(after, recs, intr, ROBOT_RADIUS, corr)
    clear_driven_path(after, recs, PATH_CLEAR, corr)
    return before, after, snaps


def frames_at(times):
    """建圖圈中指定時刻最近的車上畫面（RGB）。"""
    want, out = sorted(times), {}
    for _topic, _t, m in read_timed(RUN / "bag", ["/camera/image_raw"]):
        st = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        for t in want:
            if t not in out or abs(out[t][0] - t) > abs(st - t):
                img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)[..., :3]
                if m.encoding.lower().startswith("bgr"):
                    img = img[..., ::-1]
                out[t] = (st, img.copy())
        if st > want[-1] + 1:
            break
    return {t: v[1] for t, v in out.items()}


def prepare():
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / "lap1208.npz"
    recs, intr, corr, loop = load_lap()
    st = np.array([r[4] for r in recs])
    dist = np.array([r[3] for r in recs])
    t0 = st[0]
    row_t = [st[np.searchsorted(dist, d)] for d in (1.0, dist[-1] * 0.18)] + [LOOP_FIRST, st[-1] - 0.5]
    pin_t = [st[np.searchsorted(dist, d)] for d in dist[-1] * np.array([0.05, 0.3, 0.55, 0.8])]
    if f.exists():
        c = np.load(f, allow_pickle=True)
        return c["data"].item()
    before, after, snaps = build_maps(recs, intr, corr, row_t)
    imgs = frames_at(row_t + pin_t)
    raw_xy = np.array([r[2] for r in recs])
    fix_xy = np.array([(corr(0, r[4]) @ np.array([r[2][0], r[2][1], 0, 1]))[:2] for r in recs])
    pkg = np.load(PKG)
    data = dict(t0=t0, st=st, dist=dist, raw_xy=raw_xy, fix_xy=fix_xy, before=before.grid(), after=after.grid(),
                snaps=snaps, imgs=imgs, row_t=row_t, pin_t=pin_t, depth={t: recs[int(np.argmin(abs(st - t)))][0] for t in row_t},
                spec=(float(pkg["resolution"]), tuple(pkg["origin_xy"])), pkg=pkg["logodds"],
                drift=0.40)   # reloc.log 第 45 行「迴環修正：漂移 0.40 m」
    np.savez(f, data=np.array(data, dtype=object))
    return data


# ---------------- 共用 ----------------
def map_rgb(grid):
    rgb = np.full(grid.shape + (3,), 0.80)
    rgb[grid == 0] = 1.0
    rgb[grid == 100] = 0.15
    return rgb


def show_map(ax, grid, spec, box):
    res, (ox, oy) = spec
    h, w = grid.shape
    ax.imshow(map_rgb(grid), origin="lower", extent=(ox, ox + w * res, oy, oy + h * res), interpolation="nearest")
    ax.set_xlim(box[0], box[1])
    ax.set_ylim(box[2], box[3])
    ax.set_xticks([])
    ax.set_yticks([])


def extent_of(d, pad=0.6):
    xy = np.vstack([d["raw_xy"], d["fix_xy"]])
    x0, y0 = xy.min(0) - pad - 1.0
    x1, y1 = xy.max(0) + pad + 1.0
    return [x0, x1, y0, y1]


def frame_box(ax, color, lw=2.0):
    for s in ax.spines.values():
        s.set_edgecolor(color)
        s.set_linewidth(lw)


# ---------------- A ----------------
def fig_a(d):
    box = extent_of(d)
    fig = plt.figure(figsize=(16, 9))
    cols = [0.115, 0.285, 0.455, 0.625]       # 畫面、深度、VIO、地圖 的左緣
    cw, ch = 0.15, 0.17
    rows = [0.69, 0.49, 0.29, 0.09]
    names = ["車上畫面", "單目深度（DA3）", "VIO 軌跡", "佔據格地圖（修正前）"]
    colors = [GREY, DEPTH_C, POSE_C, MAP_C]
    for x, n, c in zip(cols, names, colors):
        fig.patches.append(FancyBboxPatch((x - 0.007, 0.065), cw + 0.014, 0.83, boxstyle="round,pad=0.002,rounding_size=0.01",
                                          transform=fig.transFigure, fc=c, alpha=0.08, ec="none"))
        fig.text(x + cw / 2, 0.915, n, ha="center", fontsize=17, weight="bold", color=c if c != GREY else "black")
    # 時間軸
    tl = fig.add_axes([0.0, 0.0, 1, 1], facecolor="none")
    tl.set_axis_off()
    tl.set_xlim(0, 1)
    tl.set_ylim(0, 1)
    tl.plot([0.05, 0.05], [0.1, 0.88], color=GREEN, lw=2.5)
    tl.text(0.05, 0.915, "時間", ha="center", fontsize=17, weight="bold")
    labels = ["起步", "繞房間", "第一次\n外觀迴環", "回到起點"]
    for i, (t, y) in enumerate(zip(d["row_t"], rows)):
        yc = y + ch / 2
        event = i >= 2
        tl.plot(0.05, yc, "o", ms=13 if event else 9, color=EVENT_C if event else GREEN, mfc="white" if event else GREEN,
                mew=2.5)
        tl.text(0.065, yc + 0.035, f"{t - d['t0']:.0f} s", fontsize=13, va="center")
        tl.text(0.065, yc - 0.03, labels[i], fontsize=12, va="center", color=EVENT_C if event else "black")
        for k in range(3):
            tl.annotate("", (cols[k + 1] - 0.006, yc), (cols[k] + cw + 0.006, yc),
                        arrowprops=dict(arrowstyle="-|>", color="#9e9e9e", lw=1.5))
        ax = fig.add_axes([cols[0], y, cw, ch])
        ax.imshow(d["imgs"][t])
        ax.set_axis_off()
        ax = fig.add_axes([cols[1], y, cw, ch])
        ax.imshow(np.asarray(d["depth"][t], float), cmap="turbo_r", vmin=0.2, vmax=4.0, aspect="auto")
        ax.set_axis_off()
        ax = fig.add_axes([cols[2], y, cw, ch])
        k = int(np.searchsorted(d["st"], t))
        ax.plot(*d["raw_xy"][:k + 1].T, color=POSE_C, lw=1.6)
        ax.plot(*d["raw_xy"][k], "o", color=POSE_C, ms=7, mec="white")
        ax.plot(*d["raw_xy"][0], "s", color=GREEN, ms=7)
        ax.set_xlim(box[0], box[1])
        ax.set_ylim(box[2], box[3])
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(0.03, 0.05, f"走了 {d['dist'][k]:.1f} m", transform=ax.transAxes, fontsize=12)
        ax = fig.add_axes([cols[3], y, cw, ch])
        show_map(ax, d["snaps"][t], d["spec"], box)
        ax.set_aspect("equal")
    # 迴環修正 → 修正後
    big = fig.add_axes([0.815, 0.2, 0.18, 0.55])
    show_map(big, d["after"], d["spec"], box)
    big.plot(*d["fix_xy"].T, color=POSE_C, lw=1.2)
    big.set_aspect("equal")
    frame_box(big, EVENT_C, 2.5)
    fig.text(0.905, 0.62, "迴環修正後的地圖", ha="center", fontsize=17, weight="bold", color=EVENT_C)
    fig.text(0.905, 0.33, f"回到起點時漂移 {d['drift']:.2f} m\n第 {LOOP_START - d['t0']:.0f} s 開始修正，{LOOP_DONE - LOOP_START:.1f} s 完成\n用 1139 張深度重畫整張地圖",
             ha="center", va="top", fontsize=13, color=EVENT_C)
    yc = rows[3] + ch / 2
    tl.annotate("", (0.81, 0.4), (cols[3] + cw + 0.006, yc), arrowprops=dict(arrowstyle="-|>", color=EVENT_C, lw=2.5,
                                                                         connectionstyle="arc3,rad=0.25"))

    fig.text(0.5, 0.965, "一次實車建圖的流程（2026-12-08，繞房間一圈）", ha="center", fontsize=21, weight="bold")
    fig.text(0.115, 0.03, "深度：紅近、藍遠（0.2–4 m）。地圖：白＝可走、黑＝障礙、灰＝沒看過。修正前的地圖每張深度照當下 VIO 位姿畫上去。",
             fontsize=12, color=GREY)
    fig.savefig(OUT / "A_建圖流程時間軸.png", dpi=150)
    plt.close(fig)


# ---------------- B ----------------
def fig_b(d):
    box = extent_of(d, pad=0.2)
    fig = plt.figure(figsize=(16, 9))
    ax = fig.add_axes([0.36, 0.17, 0.42, 0.72])
    show_map(ax, d["after"], d["spec"], box)
    tt = d["st"] - d["t0"]
    sc = ax.scatter(*d["fix_xy"].T, c=tt, cmap="viridis", s=6, zorder=3)
    ax.set_aspect("equal")
    cax = fig.add_axes([0.42, 0.11, 0.3, 0.022])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.set_label("建圖經過時間（秒）")
    ax.set_title("迴環修正後的地圖與軌跡（顏色＝時間）", fontsize=17, weight="bold")
    pin_colors = ["#1565c0", "#ef6c00", "#6a1b9a", "#00897b"]
    for i, t in enumerate(d["pin_t"]):
        k = int(np.searchsorted(d["st"], t))
        p = d["fix_xy"][k]
        ax.plot(p[0], p[1] + 0.12, marker="v", ms=20, color=pin_colors[i], mec="white", mew=1.5, zorder=5)
        ax.text(p[0], p[1] + 0.42, str(i + 1), ha="center", fontsize=16, weight="bold", color=pin_colors[i], zorder=6,
                bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec=pin_colors[i], lw=1.5))
        ia = fig.add_axes([0.01 + (i % 2) * 0.172, 0.53 - (i // 2) * 0.4, 0.165, 0.293])
        ia.imshow(d["imgs"][t])
        ia.set_xticks([])
        ia.set_yticks([])
        frame_box(ia, pin_colors[i], 3)
        ia.set_title(f"{i + 1}　第 {t - d['t0']:.0f} s 的車上畫面", fontsize=13, color=pin_colors[i])
    # 起點附近放大：修正前 / 後，頭尾兩段路線
    s0 = d["fix_xy"][0]
    zb = [s0[0] - 1.0, s0[0] + 1.0, s0[1] - 0.75, s0[1] + 0.75]
    n = len(d["dist"])
    head = d["dist"] <= d["dist"][-1] * 0.1
    tail = d["dist"] >= d["dist"][-1] * 0.9
    for j, (grid, xy, title, c) in enumerate(((d["before"], d["raw_xy"], "修正前", RED), (d["after"], d["fix_xy"], "修正後", GREEN))):
        za = fig.add_axes([0.80, 0.52 - j * 0.42, 0.19, 0.33])
        show_map(za, grid, d["spec"], zb)
        za.plot(*xy[head].T, color=BLUE, lw=2.5, label="出發的一段")
        za.plot(*xy[tail].T, color=ORANGE, lw=2.5, label="回來的一段")
        za.plot(*xy[0], "s", color=GREEN, ms=10, mec="white")
        za.plot(*xy[-1], "X", color="black", ms=11, mec="white")
        gap = float(np.linalg.norm(xy[-1] - xy[0]))
        za.set_aspect("equal")
        za.set_title(f"{title}：終點離起點 {gap:.2f} m", fontsize=14, color=c)
        frame_box(za, c, 2.5)
        if j == 0:
            za.legend(fontsize=11, loc="lower right", framealpha=0.9)
    ax.add_patch(Rectangle((zb[0], zb[2]), zb[1] - zb[0], zb[3] - zb[2], fill=False, ec=RED, lw=2, ls="--", zorder=6))
    fig.text(0.895, 0.93, "起點附近放大（■ 起點、× 終點）", ha="center", fontsize=14, weight="bold")
    fig.text(0.01, 0.03, "2026-12-08 實車繞房間一圈；位置是系統估計值（沒有外部真值）。修正前後的地圖用同一批 1139 張深度重建。",
             fontsize=12, color=GREY)
    fig.savefig(OUT / "B_地圖與畫面對照.png", dpi=150)
    plt.close(fig)


# ---------------- C ----------------
# 欄：hw/launcher.py 的流程階段（PHASES）與「只錄影＋自動駕駛」模式；VIO 失效恢復是 nav/vio_guard.py 的 recovering 狀態，任何階段都可能進入。
# 格子：(狀態, 說明)；2 = 運作、1 = 部分運作、0 = 不運作。依據：scripts/run_real.sh（各節點在哪個階段啟動）、
# nav/live_mapper.py（map_load 時鎖住並即時更新 live_update、迴環時 replay_records 重建、VIO 失效回滾只在建圖圈）、
# nav/vio_guard.py（恢復中只轉發遙控）、drive/auto_drive.py（完整模式只在建圖圈能按）。
MODE_COLS = ["建圖圈", "迴環修正", "開機定位", "自主導航", "自動補掃", "VIO 失效\n恢復", "只錄影＋\n自動駕駛"]
MODE_ROWS = [
    ("手機相機＋IMU", [(2, ""), (2, ""), (2, ""), (2, ""), (2, ""), (2, ""), (2, "")]),
    ("VIO（OpenVINS）", [(2, ""), (2, ""), (2, ""), (2, ""), (2, ""), (1, "重啟"), (0, "")]),
    ("DA3 深度", [(2, ""), (2, ""), (2, ""), (2, ""), (2, ""), (2, ""), (0, "")]),
    ("佔據格建圖", [(2, "邊開邊畫"), (2, "整張重畫"), (1, "鎖住＋即時更新"), (1, "鎖住＋即時更新"), (2, "補進地圖"), (1, "回滾 5 s"), (0, "")]),
    ("外觀迴環", [(2, "累積迴環"), (2, "位姿圖修正"), (0, ""), (0, ""), (0, ""), (0, ""), (0, "")]),
    ("重新定位", [(0, ""), (0, ""), (2, "認出位置"), (2, "持續錨定"), (2, "持續錨定"), (2, "重新錨定"), (0, "")]),
    ("Nav2 導航", [(0, ""), (0, ""), (0, ""), (2, ""), (2, "自己選點"), (1, "指令不轉發"), (0, "")]),
    ("看畫面模型＋學生深度", [(1, "按了才開"), (0, ""), (0, ""), (0, ""), (0, ""), (0, ""), (2, "")]),
    ("安全監控", [(2, ""), (2, ""), (2, ""), (2, ""), (2, ""), (2, "停車、重啟"), (0, "不經過")]),
]


def fig_c():
    fill = {2: "#4f8fdc", 1: "#bcd5f2", 0: "#f2f2f2"}
    fig, ax = plt.subplots(figsize=(16, 9))
    nr, nc = len(MODE_ROWS), len(MODE_COLS)
    for r, (name, cells) in enumerate(MODE_ROWS):
        for c, (v, note) in enumerate(cells):
            ax.add_patch(FancyBboxPatch((c + 0.06, nr - r - 1 + 0.08), 0.88, 0.84, boxstyle="round,pad=0,rounding_size=0.08",
                                        fc=fill[v], ec="white", lw=1))
            if note:
                ax.text(c + 0.5, nr - r - 0.5, note, ha="center", va="center", fontsize=13,
                        color="white" if v == 2 else "black")
        ax.text(-0.1, nr - r - 0.5, name, ha="right", va="center", fontsize=15)
    for c, name in enumerate(MODE_COLS):
        ax.text(c + 0.5, nr + 0.15, name, ha="center", va="bottom", fontsize=15, weight="bold",
                color=EVENT_C if "失效" in name else "black")
    ax.axvline(5, color=EVENT_C, lw=1.5, ls="--", ymax=0.93)
    ax.set_xlim(-3.2, nc + 0.1)
    ax.set_ylim(-1.45, nr + 1.2)
    ax.set_axis_off()
    ax.text(-3.2, nr + 1.05, "各操作模式下，哪些模組在運作", fontsize=21, weight="bold")
    ax.annotate("", (5, nr + 0.85), (0, nr + 0.85), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.5))
    ax.text(2.5, nr + 0.92, "網頁流程依序進行（建新地圖：建圖圈 → 迴環修正 → 導航；用舊地圖：開機定位 → 導航）", ha="center",
            fontsize=12, color=GREY)
    for i, (v, lab) in enumerate(((2, "運作"), (1, "部分運作"), (0, "不運作"))):
        ax.add_patch(Rectangle((0.06 + i * 1.6, -0.85), 0.35, 0.45, fc=fill[v], ec="#bbbbbb"))
        ax.text(0.5 + i * 1.6, -0.62, lab, va="center", fontsize=13)
    ax.text(-3.2, -1.25, "依程式核對：scripts/run_real.sh、nav/live_mapper.py、nav/vio_guard.py、drive/auto_drive.py",
            ha="left", va="center", fontsize=12, color=GREY)
    fig.tight_layout()
    fig.savefig(OUT / "C_模式運作矩陣.png", dpi=150)
    plt.close(fig)


# ---------------- D ----------------
# 紀錄 058 第 33–39 行：模擬、離線、強 / 弱激勵各 3 個種子的 ATE（m），每幀耗時中位（ms）。
LOC = [  # (名稱, 每幀 ms, 強激勵 ATE, 弱激勵 ATE（None = 發散）, 是否本專題)
    ("單目（本專題）", 33, [0.20, 0.29, 0.23], None, True),
    ("單目＋霍爾編碼器", 34, [0.09, 0.08, 0.10], [0.63, 0.41, 0.34], False),
    ("單目＋20 格碼盤", 36, [0.12, 0.10, 0.12], [1.50, 0.71, 1.10], False),
    ("雙目", 39, [0.04, 0.03, 0.06], [0.08, 0.04, 0.07], False),
    ("雙目＋霍爾編碼器", 40, [0.03, 0.04, 0.04], [0.07, 0.04, 0.12], False),
]


def fig_d():
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.5), sharey=True)
    for ax, (k, title) in zip(axes, ((2, "強激勵（車子晃動明顯）"), (3, "弱激勵（平穩行駛）"))):
        for name, ms, *vals, ours in LOC:
            v = vals[k - 2]
            color, mk, size = (EVENT_C, "o", 16) if ours else (BLUE, "s", 11)
            if v is None:
                ax.plot(ms, 3.0, marker="^", ms=size, color=color)
                ax.text(ms + 0.3, 3.0, f"{name}\n3/3 發散", va="center", fontsize=13, color=color, weight="bold")
                continue
            ax.plot([ms] * len(v), v, "o", ms=5, color=color, alpha=0.5)
            ax.plot(ms, np.mean(v), marker=mk, ms=size, color=color, mec="white", mew=1.5)
            ax.text(ms + 0.3, np.mean(v), name, va="center", fontsize=13, color=color, weight="bold" if ours else None)
        ax.axhspan(2.0, 4.5, color="#fdecea", zorder=0)
        ax.set_yscale("log")
        ax.set_ylim(0.02, 4.5)
        ax.set_xlim(31.5, 44.5)
        ax.set_title(title, fontsize=17, weight="bold")
        ax.set_xlabel("每幀處理時間中位數（ms）：越左越快", fontsize=13)
        ax.grid(alpha=0.3, which="both")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("軌跡誤差 ATE（m，對數座標）：越下越準", fontsize=13)
    axes[0].set_yticks([0.03, 0.1, 0.3, 1, 3], ["0.03", "0.1", "0.3", "1", "發散"])
    fig.suptitle("定位方法：速度與誤差（模擬、同一批錄影離線重跑，各 3 個場景）", fontsize=20, weight="bold")
    fig.text(0.01, 0.015, "大點＝3 個場景平均，小點＝各場景。雙目與編碼器需要加硬體，只當對照組。模擬的乾淨影像（不是手機畫質）。資料：更新紀錄 058。",
             fontsize=12, color=GREY)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(OUT / "D_定位速度與誤差.png", dpi=150)
    plt.close(fig)


def main() -> None:
    setup_font()
    OUT.mkdir(parents=True, exist_ok=True)
    d = prepare()
    pkg_occ = np.asarray(d["pkg"]) > 0.6
    aft = d["after"] == 100
    print("重建的修正後地圖和地圖包 occupied 格的一致率", round(float((pkg_occ == aft).mean()), 4),
          "occupied 數", int(aft.sum()), int(pkg_occ.sum()))
    for name, g in (("修正前", d["before"]), ("修正後", d["after"])):
        print(name, "occupied", int((g == 100).sum()), "free", int((g == 0).sum()))
    print("列時間", [round(t - d["t0"], 1) for t in d["row_t"]], "圖釘", [round(t - d["t0"], 1) for t in d["pin_t"]])
    fig_a(d)
    fig_b(d)
    fig_c()
    fig_d()


if __name__ == "__main__":
    main()
