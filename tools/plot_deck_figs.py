"""簡報用的圖：照投影片上的實際尺寸重畫或裁切（字級即投影片上的 pt）。

  pixi run python tools/plot_deck_figs.py     # 輸出 outputs/deck_figs/
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import plot_failure_cases as fail  # noqa: E402

SRC = ROOT / "report_assets"
OUT = ROOT / "outputs/deck_figs"


def crop(name: str, box: tuple, out: str) -> None:
    Image.open(SRC / name).convert("RGB").crop(box).save(OUT / out)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    font_manager.fontManager.addfont(fail.FONT)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=fail.FONT).get_name(),
                         "font.size": 12})
    for panel, name, title in ((fail.abort_panel, "fail_abort.png", "導航中止：定位車速和指令對不上"),
                               (fail.lost_panel, "fail_lost.png", "相機斷線：估計位置飄走")):
        fig, ax = plt.subplots(figsize=(5.6, 2.05))
        panel(ax)
        ax.set_title(title, fontsize=14, loc="left")
        for t in ax.texts:
            t.set_fontsize(11)
        if ax.get_legend():
            ax.legend(fontsize=9, loc="upper left", frameon=False)
            ax.set_ylim(0, 0.75)
            for t in list(ax.texts):
                if t.get_text().startswith("車子靜止"):
                    t.remove()
        else:
            ax.set_ylabel("離出發點（m）")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(pad=0.3)
        fig.savefig(OUT / name, dpi=220)
        plt.close(fig)
    ov = "7_diagrams/system_overview_real.png"
    crop(ov, (54, 152, 543, 519), "ov_cam.png")
    crop(ov, (678, 152, 1167, 519), "ov_depth.png")
    crop(ov, (1301, 152, 1850, 681), "ov_map.png")
    crop("3_trajectory/real_nav_1216.png", (299, 66, 1885, 1262), "nav_map.png")
    for r, y in enumerate((39, 254, 470)):
        for c, x in enumerate((11, 260, 509, 759)):
            crop("8_models/compare_depth_images.png", (x, y, x + 241, y + 181), f"cmp_{r}{c}.png")


if __name__ == "__main__":
    main()
