"""放實際畫面的系統總覽圖：12-16 實車導航（目標 1）同一時刻的手機畫面、DA3 深度、地圖與路線、IMU、馬達指令。

  pixi run python tools/plot_system_overview.py      # 輸出 report_assets/7_diagrams/system_overview_real.png
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import ConnectionPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mapping.occupancy import MapperParams  # noqa: E402
from tools.bag_utils import read_timed  # noqa: E402
from tools.plot_real_nav import FONT, MAP, goals_from_log, poses_in_map  # noqa: E402

RUN = ROOT / "outputs/real/nav1216_20261216_153625"
AT_S = 7.0   # 目標開始後幾秒（這個時刻畫面裡沒有人）


def stamp_of(msg) -> float:
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def main() -> None:
    font_manager.fontManager.addfont(FONT)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
    t0, _, goal, t1, _ = goals_from_log(RUN / "nav2.log")[0]
    depth_z = np.load(RUN / "nav_depth.npz")
    k = int(np.argmin(np.abs(depth_z["stamps"] - (t0 + AT_S))))
    now = float(depth_z["stamps"][k])
    depth = depth_z["depth"][k].astype(np.float32)

    frame, plan, imu, cmd = None, None, [], []
    for topic, t_ns, m in read_timed(RUN / "bag", ["/camera/image_raw", "/plan", "/imu/data", "/cmd_vel"]):
        t = t_ns * 1e-9
        if topic == "/camera/image_raw" and abs(stamp_of(m) - now) < 0.02:
            rgb = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)
            frame = rgb if m.encoding == "rgb8" else rgb[..., ::-1]
        elif topic == "/plan" and t <= now and m.poses:
            plan = np.array([(p.pose.position.x, p.pose.position.y) for p in m.poses])
        elif topic == "/imu/data" and abs(t - now) <= 3:
            imu.append((t - now, m.angular_velocity.z))
        elif topic == "/cmd_vel" and abs(t - now) <= 3:
            cmd.append((t - now, m.linear.x, m.angular.z))
    assert frame is not None and plan is not None, "找不到同一時刻的畫面或路線"
    imu, cmd = np.array(imu), np.array(cmd)
    poses = poses_in_map(RUN)
    path = poses[(poses[:, 0] >= t0) & (poses[:, 0] <= now)][:, 1:]

    fig = plt.figure(figsize=(16, 9))
    fig.text(0.5, 0.955, "系統總覽：實車導航的同一時刻", ha="center", fontsize=27, weight="bold")

    cam = fig.add_axes([0.02, 0.52, 0.27, 0.34])
    cam.imshow(frame)
    cam.set_title("① 車上手機畫面", fontsize=18)
    dep = fig.add_axes([0.345, 0.52, 0.27, 0.34])
    dep.imshow(np.where(depth > 0, np.minimum(depth, 4.0), 4.0), cmap="turbo_r", vmin=0, vmax=4)
    dep.set_title("② 單目深度（DA3）", fontsize=18)
    dep.set_xlabel("紅：近　藍紫：遠（0–4 m）", fontsize=12)
    for a in (cam, dep):
        a.set_xticks([])
        a.set_yticks([])

    z, par = np.load(MAP), MapperParams()
    lo, res, origin = z["logodds"], float(z["resolution"]), z["origin_xy"]
    img = np.full(lo.shape, 0.80)
    img[lo <= par.free_threshold] = 1.0
    img[lo >= par.occupied_threshold] = 0.0
    mp = fig.add_axes([0.66, 0.37, 0.32, 0.49])
    mp.imshow(img, cmap="gray", vmin=0, vmax=1, origin="lower", interpolation="nearest",
              extent=[origin[0], origin[0] + lo.shape[1] * res, origin[1], origin[1] + lo.shape[0] * res])
    mp.plot(*plan.T, color="#2e7d32", lw=3, ls="--", label="規劃路線")
    mp.plot(*path.T, color="#1565c0", lw=3.5, label="走過的軌跡（估計）")
    mp.plot(*path[-1], "o", color="#ef6c00", ms=13, mec="black", label="車子目前位置")
    mp.plot(*goal, "*", color="#c62828", ms=20, mec="black", label="目標")
    mp.set_xlim(-1.2, 4.3)
    mp.set_ylim(-1.3, 4.0)
    mp.set_xticks([])
    mp.set_yticks([])
    mp.set_title("③ 地圖（事先建好）與路線", fontsize=18)
    mp.legend(loc="lower right", fontsize=12, framealpha=0.95)

    gy = fig.add_axes([0.06, 0.09, 0.23, 0.23])
    gy.plot(*imu.T, color="#555555", lw=1)
    gy.axvline(0, color="#ef6c00", lw=2)
    gy.set_title("④ IMU 轉速（rad/s）", fontsize=17)
    gy.set_xlabel("秒（0 = 上面畫面的時刻）", fontsize=12)

    cv = fig.add_axes([0.70, 0.09, 0.26, 0.17])
    cv.plot(cmd[:, 0], cmd[:, 1], color="#1565c0", lw=2, label="前進（m/s）")
    cv.plot(cmd[:, 0], cmd[:, 2], color="#c62828", lw=2, label="轉向（rad/s）")
    cv.axvline(0, color="#ef6c00", lw=2)
    cv.legend(fontsize=11)
    cv.set_title("⑤ 送給馬達的指令", fontsize=17)

    fig.text(0.48, 0.21, "定位（OpenVINS）\n畫面 + IMU → 車子位置", ha="center", va="center", fontsize=18,
             bbox=dict(boxstyle="round,pad=0.8", fc="#BBDEFB", ec="#444444"))

    def link(a, xa, b, xb, label="", at=None):
        fig.add_artist(ConnectionPatch(xa, xb, coordsA=a, coordsB=b, arrowstyle="-|>", mutation_scale=22, lw=2.2,
                                       color="#333333"))
        if label:
            fig.text(*at, label, ha="center", va="center", fontsize=13, bbox=dict(fc="white", ec="none", pad=2))

    f = fig.transFigure
    link(f, (0.292, 0.69), f, (0.343, 0.69), "估深度", (0.318, 0.73))
    link(f, (0.617, 0.69), f, (0.668, 0.69), "避開眼前\n的障礙", (0.642, 0.755))
    link(f, (0.20, 0.515), f, (0.41, 0.275))
    link(f, (0.295, 0.21), f, (0.385, 0.21))
    link(f, (0.575, 0.25), f, (0.668, 0.45), "車子位置", (0.62, 0.35))
    link(f, (0.82, 0.365), f, (0.82, 0.30))
    fig.text(0.835, 0.335, "Nav2 → 安全監控", ha="left", va="center", fontsize=13)

    out = ROOT / "report_assets/7_diagrams/system_overview_real.png"
    fig.savefig(out, dpi=120)
    print(out, f"時刻 = 目標開始後 {now - t0:.1f} s，IMU {len(imu)} 筆，指令 {len(cmd)} 筆")


if __name__ == "__main__":
    main()
