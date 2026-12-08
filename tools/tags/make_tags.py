"""產生可列印的 AprilTag 36h11 貼紙（A4、一頁一張，用來量實車深度誤差與漂移）。

用法：
  .pixi/envs/default/bin/python tools/tags/make_tags.py --ids 0-11 --size-cm 15 --out outputs/markers/tags.pdf

每頁：黑框邊長 size-cm（列印時選「實際大小 / 100%」，印好後用尺量黑框邊長再回報），
外圍留白、下方印 ID 與 10 cm 比例尺（量它可確認印表機沒縮放）。
"""
import argparse

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DPI = 300
A4 = (2480, 3508)  # 300 dpi 的 A4 像素


def cm2px(cm: float) -> int:
    return int(round(cm / 2.54 * DPI))


def parse_ids(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def page(tag_id: int, size_cm: float, dictionary) -> Image.Image:
    cells = dictionary.markerSize + 2              # 36h11：6×6 資料 + 兩側各 1 格黑框
    cell = cm2px(size_cm) // cells
    side = cell * cells
    tag = cv2.aruco.generateImageMarker(dictionary, tag_id, side)
    img = Image.new("L", A4, 255)
    x0, y0 = (A4[0] - side) // 2, cm2px(3)
    img.paste(Image.fromarray(tag), (x0, y0))
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 70)
    except OSError:
        font = ImageFont.load_default()
    ty = y0 + side + cm2px(1.5)
    real_cm = side / DPI * 2.54
    d.text((x0, ty), f"AprilTag 36h11  ID {tag_id}   black square {real_cm:.2f} cm", fill=0, font=font)
    ly = ty + cm2px(1.5)
    d.line([(x0, ly), (x0 + cm2px(10), ly)], fill=0, width=6)
    for x in (x0, x0 + cm2px(10)):
        d.line([(x, ly - 25), (x, ly + 25)], fill=0, width=6)
    d.text((x0, ly + 35), "10 cm (check print scale)", fill=0, font=font)
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="0-11")
    ap.add_argument("--size-cm", type=float, default=15.0)
    ap.add_argument("--out", default="outputs/markers/tags.pdf")
    a = ap.parse_args()
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    pages = [page(i, a.size_cm, dictionary) for i in parse_ids(a.ids)]
    pages[0].save(a.out, save_all=True, append_images=pages[1:], resolution=DPI)
    print(f"{len(pages)} 頁 → {a.out}")


if __name__ == "__main__":
    main()
