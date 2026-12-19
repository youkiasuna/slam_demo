"""LingBot-MAP 重建的彩色點雲（舊專案 lingbot_map，2026-08-18 那次錄影）：俯視與斜視兩張並排。

來源：/media/ee303/1tb/lingbot_map/outputs/maps/20260818_dense.ply（LingBot-MAP demo.py 輸出，323872666 點，
每點 xyz、RGB、confidence；垂直軸是 -Y，見 20260818_clean/cleaning_stats.json）。
每 STRIDE 點取 1 點、只留 confidence ≥ MIN_CONF，再用正交投影＋深度緩衝（每個像素留離視點最近的點）畫成影像；
不用 matplotlib 3D 散點，點數多時才看得出顏色細節。
LingBot-MAP 的尺度沒有驗證過（更新紀錄 011），所以圖上不畫公尺刻度。圖上不寫標題，標題由 tools/retitle_report_figs.py 加。

  pixi run python tools/plot_lingbot_cloud.py outputs/fig_review/src/lingbot_cloud.png
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from make_simple_figs import setup_fonts  # noqa: E402

PLY = Path("/media/ee303/1tb/lingbot_map/outputs/maps/20260818_dense.ply")
STRIDE = 20
MIN_CONF = 2.0
WIDTH = 1500          # 每張影像寬（px）
FS = 22


def load(path: Path):
    with open(path, "rb") as f:
        head = 0
        while True:
            line = f.readline()
            head += len(line)
            if line.strip() == b"end_header":
                break
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1"), ("c", "<f4")])
    a = np.array(np.memmap(path, dt, "r", offset=head)[::STRIDE])
    a = a[a["c"] >= MIN_CONF]
    xyz = np.c_[a["x"], a["z"], -a["y"]]            # 東、北、上（垂直軸是 -Y）
    rgb = np.c_[a["r"], a["g"], a["b"]]
    lo, hi = np.percentile(xyz, 0.5, axis=0), np.percentile(xyz, 99.5, axis=0)
    k = np.all((xyz >= lo) & (xyz <= hi), axis=1)
    return xyz[k], rgb[k]


def render(uv, depth, rgb, width, splat=2):
    """正交投影：uv 平面座標、depth 越大越遠；每個像素留最近的點，點畫成 splat×splat。"""
    lo, hi = uv.min(0), uv.max(0)
    s = (width - 1 - splat) / (hi[0] - lo[0])
    height = int((hi[1] - lo[1]) * s) + splat + 1
    px = ((uv - lo) * s).astype(int)
    img = np.full((height, width, 3), 255, np.uint8)
    o = np.argsort(-depth)                        # 遠的先畫，近的後畫蓋掉
    for dx in range(splat):
        for dy in range(splat):
            img[height - 1 - (px[o, 1] + dy), px[o, 0] + dx] = rgb[o]
    return img


def main() -> None:
    out = Path(sys.argv[1])
    setup_fonts()
    xyz, rgb = load(PLY)
    print(f"抽出 {len(xyz)} 點（每 {STRIDE} 點取 1、confidence ≥ {MIN_CONF}）")
    c = xyz - xyz.mean(0)
    top = render(c[:, :2], -c[:, 2], rgb, WIDTH)              # 由上往下看：高的蓋住低的
    az, el = np.radians(-35), np.radians(40)                  # 斜視：繞垂直軸轉 az，再往下俯 el
    x1 = c[:, 0] * np.cos(az) - c[:, 1] * np.sin(az)
    y1 = c[:, 0] * np.sin(az) + c[:, 1] * np.cos(az)
    v = c[:, 2] * np.cos(el) + y1 * np.sin(el)
    d = y1 * np.cos(el) - c[:, 2] * np.sin(el)
    obl = render(np.c_[x1, v], d, rgb, WIDTH)

    h = max(top.shape[0], obl.shape[0])
    fig, axs = plt.subplots(1, 2, figsize=(2 * WIDTH / 150, h / 150 + 0.8), dpi=150)
    for ax, im, t in zip(axs, (top, obl), ("俯視", "斜視")):
        ax.imshow(im, interpolation="nearest")
        ax.set_title(t, fontsize=FS, pad=10)
        ax.axis("off")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.92, bottom=0.005, wspace=0.03)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight", pad_inches=0.1)
    print(out)


if __name__ == "__main__":
    main()
