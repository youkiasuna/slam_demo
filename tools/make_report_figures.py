"""從 outputs/ 的實際結果畫報告用的圖（docs/report/figures/）和對應數字（docs/report/data/）。

  pixi run python tools/make_report_figures.py            # 全部
  pixi run python tools/make_report_figures.py 06 10      # 只畫指定編號

outputs/ 不在 git 裡，所以只有留著原始結果的電腦能重畫；畫好的圖和 CSV 有進 git。
Gazebo 真值只在這裡當評估用。
"""
from __future__ import annotations

import csv
import json
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
OUT, FIG, DATA = ROOT / "outputs", ROOT / "docs/report/figures", ROOT / "docs/report/data"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": ["Noto Sans CJK TC", "Noto Sans CJK JP", "DejaVu Sans"], "axes.unicode_minus": False,
    "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": "#bbbbbb", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "axes.titlelocation": "left",
    "axes.titlesize": 12, "legend.frameon": False, "figure.facecolor": "white", "savefig.dpi": 160,
})
DIVERGED_M = 10.0   # ATE 超過這個值就畫在「發散」那一列（實際值都是數百 m 以上）


def run_dir(pattern: str) -> Path:
    hits = sorted(OUT.glob(pattern))
    if len(hits) != 1:
        raise FileNotFoundError(f"{pattern}：找到 {len(hits)} 個")
    return hits[0]


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(fig, name: str, header: list[str] | None = None, rows: list | None = None) -> None:
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    if rows is not None:
        with open(DATA / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header)
            w.writerows([[f"{v:.4f}" if isinstance(v, float) else v for v in r] for r in rows])
    print("寫出", name)


def dots(ax, cats: list[str], series: list[tuple[str, str, list[list[float]]]]) -> None:
    """橫向點圖，對數軸；發散的畫在右邊的灰底區。"""
    n = len(series)
    ax.axvspan(DIVERGED_M, 40, color="#f1f1f1", zorder=0)
    ax.text(20, -0.62, "發散", ha="center", va="center", color=MUTED, fontsize=10)
    for si, (_, color, vals) in enumerate(series):
        for ci, v in enumerate(vals):
            y = ci + (si - (n - 1) / 2) * 0.26
            for k, a in enumerate(v):
                x = 20 * 1.18 ** (k - 1) if a > DIVERGED_M else a
                ax.plot(x, y, "o", ms=8, color=color, mec="white", mew=1.2, clip_on=False)
    ax.set_xscale("log")
    ax.set_xlim(0.02, 40)
    ax.set_xticks([0.03, 0.1, 0.3, 1, 3], ["0.03", "0.1", "0.3", "1", "3"])
    ax.minorticks_off()
    ax.set_yticks(range(len(cats)), cats, color=INK)
    ax.set_ylim(len(cats) - 0.5, -0.8)
    ax.grid(axis="y", visible=False)


def legend(ax, items, **kw) -> None:
    ax.legend([Line2D([], [], marker="o", ls="", ms=8, color=c) for _, c in items], [n for n, _ in items], **kw)


def grid_map(ax, logodds, origin, res) -> None:
    g = np.ones(logodds.shape)
    g[logodds <= -0.6], g[logodds >= 0.6] = 0, 2
    ext = [origin[0], origin[0] + g.shape[1] * res, origin[1], origin[1] + g.shape[0] * res]
    ax.imshow(g, origin="lower", extent=ext, cmap=ListedColormap(["white", "#dcdcdc", "#4a4a4a"]), vmin=0, vmax=2,
              interpolation="nearest")
    iy, ix = np.nonzero(g != 1)
    ax.set_xlim(origin[0] + ix.min() * res - 0.3, origin[0] + ix.max() * res + 0.3)
    ax.set_ylim(origin[1] + iy.min() * res - 0.3, origin[1] + iy.max() * res + 0.3)
    ax.set(aspect="equal", xlabel="x (m)", ylabel="y (m)")
    ax.grid(False)


def fig01() -> None:
    rows = read_csv(OUT / "reports/slam_compare_20261023_183459.csv")
    runs = [("seed123_chassis_imu200_smooth_20261023_172913", "場景 123\n平順"),
            ("seed42_chassis_imu200_smooth_strong_20261023_170143", "場景 42\n速度變化大"),
            ("seed42_chassis_imu200_stopturn_20261023_174911", "場景 42\n走走停停"),
            ("seed42_phone_imu200_smooth_20261023_173414", "場景 42\nIMU 在手機、200 Hz"),
            ("seed42_phone_imu60_smooth_20261023_173915", "場景 42\nIMU 在手機、60 Hz")]
    pick = {(r["run"], r["label"]): r for r in rows}
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
    out = []
    for i, (run, name) in enumerate(runs):
        for lab, color, dy in (("openvins", BLUE, -0.17), ("orbslam3_rt", ORANGE, 0.17)):
            r = pick[run, lab]
            ate, av = float(r["ate_se3_m"]), float(r["availability"]) * 100
            out.append([run, lab, ate, av])
            for ax, v, t in ((axs[0], ate, f"{ate:.2f}"), (axs[1], av, f"{av:.0f}%")):
                ax.barh(i + dy, v, 0.3, color=color)
                ax.text(v, i + dy, " " + t, va="center", fontsize=10)
    axs[0].set(title="軌跡誤差 ATE（越小越好）", xlabel="m", xlim=(0, 0.42), xticks=[0, 0.1, 0.2, 0.3, 0.4])
    axs[1].set(title="有定位輸出的時間比例（越大越好）", xlabel="%", xlim=(0, 115))
    axs[0].set_yticks(range(len(runs)), [n for _, n in runs], color=INK)
    axs[0].invert_yaxis()
    for ax in axs:
        ax.grid(axis="y", visible=False)
    fig.legend([Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE)], ["OpenVINS", "ORB-SLAM3（即時輸出）"],
               loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    save(fig, "01_sim_openvins_vs_orbslam3", ["run", "method", "ate_m", "availability_pct"], out)


def fig02() -> None:
    rows = read_csv(OUT / "reports/wheel058_compare_20261031_191046.csv")
    methods = [("mono", "單目"), ("mono_wheel", "單目 + 輪速計"), ("stereo", "雙目"), ("stereo_wheel", "雙目 + 輪速計")]
    val = lambda kind, m: [float(r["ate_se3_m"]) for r in rows if f"_{kind}_" in r["run"] and r["label"] == m]
    fig, ax = plt.subplots(figsize=(9, 3.9))
    ser = [("速度有變化、有轉彎", BLUE, [val("strong", m) for m, _ in methods]),
           ("慢速、幾乎等速", ORANGE, [val("weak", m) for m, _ in methods])]
    dots(ax, [n for _, n in methods], ser)
    ax.set_xlabel("軌跡誤差 ATE（m，對數軸；每種 3 個場景）")
    legend(ax, [(n, c) for n, c, _ in ser], loc="upper center", ncol=2, bbox_to_anchor=(0.45, 1.16))
    save(fig, "02_sim_mono_stereo_wheel", ["motion", "method", "ate_m"],
         [[k, m, a] for k in ("strong", "weak") for m, _ in methods for a in val(k, m)])


def fig03() -> None:
    rows = read_csv(OUT / "reports/fault_final.csv")
    conds = [("base", "不注入"), ("off5", "時間差 5 ms"), ("off10", "時間差 10 ms"), ("off20", "時間差 20 ms"),
             ("off50", "時間差 50 ms"), ("jit2", "時間抖動 2 ms"), ("jit5", "時間抖動 5 ms"), ("jit10", "時間抖動 10 ms"),
             ("drop5", "掉幀 5%"), ("drop20", "掉幀 20%"), ("delay50", "延遲 50 ms"), ("delay100", "延遲 100 ms"),
             ("delay200", "延遲 200 ms")]
    val = lambda c: [(r["run"], float(r["ate_se3_m"])) for r in rows
                     if r["run"].split("_")[1] == c and not r["run"].endswith("nocalib")]
    fig, ax = plt.subplots(figsize=(9, 5.6))
    dots(ax, [n for _, n in conds], [("", BLUE, [[a for _, a in val(c)] for c, _ in conds])])
    ax.set_xlabel("軌跡誤差 ATE（m，對數軸；3 個場景，場景 123 的「不注入」「延遲 100 ms」有重跑）")
    save(fig, "03_sim_fault_injection", ["condition", "run", "ate_m"], [[c, r, a] for c, _ in conds for r, a in val(c)])


def draw_world(ax, man) -> None:
    for o in man["obstacles"]:
        rot = np.degrees(o.get("yaw", 0.0))
        ax.add_patch(Rectangle((o["x"] - o["sx"] / 2, o["y"] - o["sy"] / 2), o["sx"], o["sy"], angle=rot,
                               rotation_point="center", color="#4a4a4a", lw=0))


def fig04() -> None:
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.9), sharey=True)
    for ax, pat, title in ((axs[0], "nav/rs20_A1_*", "先繞兩圈建圖，再自己開 4 個目標"),
                           (axs[1], "nav/rs20_B1_*", "換出發點、載入剛才的地圖，再開 4 個目標")):
        d = run_dir(pat)
        man, tr = json.load(open(d / "world.json")), np.loadtxt(d / "truth.tum")
        res, ev = json.load(open(d / "goals_log.json"))["results"], json.load(open(d / "eval_nav.json"))
        t0 = res[0]["start_s"]
        draw_world(ax, man)
        a, b = tr[tr[:, 0] < t0], tr[tr[:, 0] >= t0]
        ax.plot(a[:, 1], a[:, 2], color="#9a9a9a", lw=1.2)
        ax.plot(b[:, 1], b[:, 2], color=BLUE, lw=2)
        ax.plot(*tr[0, 1:3], "s", ms=9, color=AQUA, mec="white")
        for i, g in enumerate(ev["goals"], 1):
            ax.plot(*g["goal"], "o", ms=11, mfc="none", mec=ORANGE, mew=2.2)
            ax.annotate(f"{i}（差 {g['goal_error_m'] * 100:.0f} cm）", g["goal"], xytext=(9, -19 if i == 2 else 9), textcoords="offset points",
                        fontsize=10, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))
        ax.set(title=title, aspect="equal", xlabel="x (m)", xlim=(-5, 5), ylim=(-4, 4))
        ax.grid(False)
    axs[0].set_ylabel("y (m)")
    fig.legend([Line2D([], [], color="#9a9a9a"), Line2D([], [], color=BLUE, lw=2),
                Line2D([], [], marker="s", ls="", color=AQUA, ms=9),
                Line2D([], [], marker="o", ls="", mfc="none", mec=ORANGE, mew=2.2, ms=10), Rectangle((0, 0), 1, 1, color="#4a4a4a")],
               ["建圖 / 開機認位置", "自動導航", "出發點", "目標", "障礙物"], loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    save(fig, "04_sim_navigation_paths")


def fig05() -> None:
    runs = ["rs9_flowB5", "rs10_B_g3", "rs10_B_g1", "rs12_flowB1", "rs13_B1", "rs13_B2", "rs14_B1"]
    fig, ax = plt.subplots(figsize=(9, 3.9))
    out = []
    ax.axvline(0.2, color=MUTED, lw=1, ls="--")
    ax.text(0.203, -0.62, "20 cm", color=MUTED, fontsize=10, va="center")
    for i, r in enumerate(runs):
        ev = json.load(open(run_dir(f"nav/{r}_2*") / "eval_nav.json"))
        for j, g in enumerate(ev["goals"], 1):
            e = g["goal_error_m"]
            out.append([r, j, g["status"], e, ev["collision_samples"]])
            ax.plot(e, i, "o", ms=9, color=BLUE if e <= 0.2 else ORANGE, mec="white", mew=1.2)
    ok = sum(o[3] <= 0.2 for o in out)
    ax.set_yticks(range(len(runs)), [f"第 {i + 1} 輪" for i in range(len(runs))], color=INK)
    ax.set(ylim=(len(runs) - 0.5, -0.9), xlim=(0, 0.5), xlabel="車子停的位置離目標多遠（m，模擬真值）")
    ax.grid(axis="y", visible=False)
    legend(ax, [(f"20 cm 內（{ok} 個）", BLUE), (f"超過 20 cm（{len(out) - ok} 個）", ORANGE)], loc="upper center", ncol=2,
           bbox_to_anchor=(0.5, 1.15))
    save(fig, "05_sim_goal_error", ["run", "goal", "status", "goal_error_m", "collision_samples"], out)


def load_keyframes() -> tuple[dict, list]:
    import nav.relocalizer  # noqa: F401  （pickle 需要）
    d = OUT / "day_1208/mappkg_full093"
    m = np.load(d / "map.npz")
    return m, pickle.load(open(d / "keyframes.pkl", "rb"))["keyframes"]


def fig06() -> None:
    m, kf = load_keyframes()
    p = np.array([k["t_map_cam"][:2, 3] for k in sorted(kf, key=lambda k: float(k["stamp"]))])
    fig, ax = plt.subplots(figsize=(8, 7))
    grid_map(ax, m["logodds"], m["origin_xy"], float(m["resolution"]))
    ax.plot(p[:, 0], p[:, 1], "o", ms=5, color=BLUE, mec="white", mew=0.6)
    ax.plot(*p[0], "s", ms=11, color=AQUA, mec="white")
    ax.legend([Rectangle((0, 0), 1, 1, fc="white", ec="#999999"), Rectangle((0, 0), 1, 1, color="#4a4a4a"),
               Rectangle((0, 0), 1, 1, color="#dcdcdc"), Line2D([], [], marker="o", ls="", color=BLUE),
               Line2D([], [], marker="s", ls="", color=AQUA, ms=9)],
              ["可以走", "障礙物", "沒看過", "存下來認路用的照片位置", "出發點"], loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.07),
              columnspacing=1.2, handletextpad=0.5)
    save(fig, "06_real_map_1208", ["x_m", "y_m"], [[float(a), float(b)] for a, b in p])


def fig07() -> None:
    img = plt.imread(OUT / "offmap_1202/r3_full_vs_loop081d.png")
    gap = np.flatnonzero((img[..., :3] > 0.99).all(axis=(0, 2)))   # 兩張圖中間的白邊
    parts = [img[:, :gap.min()], img[:, gap.max() + 1:]]
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.2))
    for ax, im, t in zip(axs, parts, ("修正前：第二圈和第一圈沒有疊在一起", "修正後：兩圈疊在同一條走道")):
        ax.imshow(im, interpolation="nearest")
        ax.set_title(t)
        ax.axis("off")
    fig.legend([Line2D([], [], color="red"), Line2D([], [], marker="o", ls="", color="#00c800", ms=9),
                Rectangle((0, 0), 1, 1, fc="white", ec="#999999"), Rectangle((0, 0), 1, 1, color="black"),
                Rectangle((0, 0), 1, 1, color="#cccccc")], ["車子軌跡", "出發點", "可以走", "障礙物", "沒看過"],
               loc="lower center", ncol=5)
    save(fig, "07_real_loop_closure")


def fig08() -> None:
    z = np.load(OUT / "real/tags1208rec_20261208_150929/tag_depth_eval.npz", allow_pickle=True)
    a, c = z["rows"], list(z["cols"])
    ref = a[:, c.index("z_pnp")]
    bins = [(0, .75), (.75, 1.25), (1.25, 2), (2, 3), (3, 6)]
    names = ["< 0.75", "0.75–1.25", "1.25–2", "2–3", "3–6"]
    ser = [("DA3 原始（現在用的）", BLUE, "da3_raw"), ("DA3 + 地板校正", ORANGE, "da3_cal"), ("學生模型 + 地板校正（12-02 用的）", AQUA, "stu_cal")]
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    out = []
    for si, (_, color, col) in enumerate(ser):
        d = a[:, c.index(col)]
        for bi, (lo, hi) in enumerate(bins):
            k = (ref >= lo) & (ref < hi) & np.isfinite(d) & (d > 0)
            v = float(np.median(d[k] / ref[k] - 1) * 100)
            out.append([names[bi], col, int(k.sum()), v])
            ax.bar(bi + (si - 1) * 0.27, v, 0.24, color=color)
            ax.text(bi + (si - 1) * 0.27, v + (4 if v >= 0 else -4), f"{v:+.0f}%", ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xticks(range(5), names, color=INK)
    ax.set(xlabel="貼紙的實際距離（m）", ylabel="估計距離的誤差（中位，%）", ylim=(-30, 330))
    ax.grid(axis="x", visible=False)
    ax.legend([Rectangle((0, 0), 1, 1, color=s[1]) for s in ser], [s[0] for s in ser], loc="upper left")
    save(fig, "08_real_depth_error", ["distance_m", "method", "samples", "median_error_pct"], out)


def fig09() -> None:
    d = OUT / "real/room1214_ip14p_20261214_162242"
    res, v = np.load(d / "pnp_1208.npy"), np.loadtxt(d / "vio_live_162307/vio.tum")
    ok = (res[:, 0] >= v[0, 0]) & (res[:, 0] <= v[-1, 0])
    b = res[ok, 2:4]
    a = np.c_[np.interp(res[ok, 0], v[:, 0], v[:, 1]), np.interp(res[ok, 0], v[:, 0], v[:, 2])]
    inl = np.ones(len(a), bool)
    for _ in range(5):      # 2D 相似對齊，去掉殘差 > 0.5 m 的再算（和 123 相同）
        ma, mb = a[inl].mean(0), b[inl].mean(0)
        u, s, vt = np.linalg.svd((b[inl] - mb).T @ (a[inl] - ma) / inl.sum())
        dd = np.diag([1, np.sign(np.linalg.det(u @ vt))])
        r = u @ dd @ vt
        k = np.trace(np.diag(s) @ dd) / ((a[inl] - ma) ** 2).sum(1).mean()
        t = mb - k * r @ ma
        err = np.linalg.norm(k * a @ r.T + t - b, axis=1)
        inl = err < 0.5
    print(f"  對齊 {inl.sum()}/{len(a)}、尺度 {k:.3f}、殘差中位 {np.median(err[inl]):.3f}、90% {np.percentile(err[inl], 90):.3f} m")
    m, _ = load_keyframes()
    p = k * v[:, 1:3] @ r.T + t
    fig, ax = plt.subplots(figsize=(8, 7))
    grid_map(ax, m["logodds"], m["origin_xy"], float(m["resolution"]))
    ax.plot(p[:, 0], p[:, 1], color=BLUE, lw=2)
    ax.plot(b[inl, 0], b[inl, 1], "o", ms=5, color=ORANGE, mec="white", mew=0.6)
    ax.legend([Line2D([], [], color=BLUE, lw=2), Line2D([], [], marker="o", ls="", color=ORANGE)],
              ["iPhone 14 Plus 自己算的路線（12-14）", "同一時間用畫面在 12-08 地圖上認出的位置"], loc="upper center", ncol=2,
              bbox_to_anchor=(0.5, 1.07))
    save(fig, "09_real_new_phone_on_old_map", ["t_s", "map_x_m", "map_y_m", "residual_m", "used"],
         [[float(x - v[0, 0]), float(q[0]), float(q[1]), float(e), int(i)] for x, q, e, i in zip(res[ok, 0], b, err, inl)])


def fig10() -> None:
    import rosbag2_py
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from rclpy.serialization import deserialize_message

    t0, t1 = 1797238654.0, 1797238673.0
    d = OUT / "real/nav1214_ip14p_20261214_164908"
    rd = rosbag2_py.SequentialReader()
    rd.open(rosbag2_py.StorageOptions(uri=str(d / "bag"), storage_id=""), rosbag2_py.ConverterOptions("", ""))
    rd.set_filter(rosbag2_py.StorageFilter(topics=["/cmd_vel", "/slam/odom"]))
    rd.seek(int(t0 * 1e9))
    cmd, vio = [], []
    while rd.has_next():
        tp, data, ts = rd.read_next()
        if ts * 1e-9 > t1:
            break
        if tp == "/cmd_vel":
            cmd.append((ts * 1e-9 - t0, deserialize_message(data, Twist).linear.x))
        else:
            vio.append((ts * 1e-9 - t0, deserialize_message(data, Odometry).twist.twist.linear.x))
    f = np.loadtxt(d / "floor_odom.csv", delimiter=",", skiprows=1)
    f = f[(f[:, 0] >= t0) & (f[:, 0] <= t1)]
    ser = [("馬達收到的指令", ORANGE, np.array(cmd)), ("地板畫面算的車速", AQUA, np.c_[f[:, 0] - t0, f[:, 2]]), ("VIO 算的車速", BLUE, np.array(vio))]
    fig, ax = plt.subplots(figsize=(10, 4.3))
    out = []
    for n, color, s in ser:
        ax.plot(s[:, 0], s[:, 1], color=color, lw=2, label=n, drawstyle="steps-post" if color == ORANGE else "default")
        out += [[n, float(x), float(y)] for x, y in s]
    ax.axvspan(15.0, 17.6, color="#f1f1f1", zorder=0)
    ax.text(16.3, 0.315, "有指令，車沒動", ha="center", color=INK)
    ax.axvline(1797238671.6245 - t0, color=MUTED, lw=1, ls="--")
    ax.text(1797238671.6245 - t0 + 0.1, 0.27, "判定\nVIO 失效", color=MUTED, fontsize=10)
    ax.set(xlabel="時間（s）", ylabel="前進速度（m/s）", xlim=(0, t1 - t0), ylim=(min(-0.05, min(v for _, _, v in out) - 0.02), 0.34))
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.45, 1.14))
    save(fig, "10_real_car_stall", ["series", "t_s", "speed_mps"], out)


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    for n in sys.argv[1:] or [f"{i:02d}" for i in range(1, 11)]:
        globals()[f"fig{n}"]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
