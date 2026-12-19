"""實車照片標註圖：框出 ESP32、MPU6050、L298N。

用法：
  python3 report_assets/13_car/make_car_photo_fig.py <照片資料夾> report_assets/13_car

照片資料夾需有 12.jpg（正前方、手機背面朝鏡頭）與 13.jpg（左前方 3/4 視角），
是組員用手機拍的原始檔（3060×4080，EXIF 方向 6），不放進 repo。
輸出圖重新存檔時不帶 EXIF（不含拍攝位置等資訊）。
框的位置是在轉正後的原圖座標上手動標的。
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
TC = 3  # Noto Sans CJK TC

# 顏色：框與標籤底色；文字一律黑色
YEL = (255, 214, 0)
GRN = (0, 200, 83)
CYN = (0, 184, 212)
GRY = (240, 240, 240)

# 13.jpg（轉正後座標）：(x0, y0, x1, y1, 名稱, 顏色, 標籤位置)
BOX13 = [
    (995, 1630, 1330, 1900, 'L298N 馬達驅動', YEL, 'above'),
    (1740, 1540, 2040, 1670, 'ESP32', GRN, 'above'),
    (1600, 1600, 1730, 1690, 'MPU6050 IMU', CYN, 'below'),
]
# 只標文字、不框：(x, y, 名稱)
TAG13 = [(560, 1330, '手機（後鏡頭朝前）'), (1330, 2010, '2 顆 18650（馬達電源）')]

BOX12 = [
    (1470, 1465, 1635, 1610, 'ESP32', GRN, 'right'),
    (1485, 1605, 1580, 1675, 'MPU6050 IMU', CYN, 'right'),
]


def load(path):
    return ImageOps.exif_transpose(Image.open(path)).convert('RGB')


def label(d, x, y, text, fill, size):
    f = ImageFont.truetype(FONT, size, index=TC)
    l, t, r, b = d.textbbox((0, 0), text, font=f)
    pad = size // 4
    w, h = r - l + 2 * pad, b - t + 2 * pad
    d.rectangle((x, y, x + w, y + h), fill=fill, outline=(0, 0, 0), width=2)
    d.text((x + pad - l, y + pad - t), text, font=f, fill=(0, 0, 0))
    return w, h


def draw(im, boxes, crop, scale, size, tags=()):
    im = im.crop(crop)
    im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    lw = max(4, round(size / 6))
    f = ImageFont.truetype(FONT, size, index=TC)
    for x0, y0, x1, y1, name, col, pos in boxes:
        x0, y0, x1, y1 = [(v - o) * scale for v, o in zip((x0, y0, x1, y1), crop[:2] * 2)]
        d.rectangle((x0 - 2, y0 - 2, x1 + 2, y1 + 2), outline=(0, 0, 0), width=lw + 4)
        d.rectangle((x0, y0, x1, y1), outline=col, width=lw)
        l, t, r, b = d.textbbox((0, 0), name, font=f)
        h = b - t + size // 2
        if pos == 'above':
            label(d, x0, y0 - h - 6, name, col, size)
        elif pos == 'below':
            label(d, x0, y1 + 6, name, col, size)
        else:
            label(d, x1 + 10, (y0 + y1) / 2 - h / 2, name, col, size)
    for x, y, name in tags:
        label(d, (x - crop[0]) * scale, (y - crop[1]) * scale, name, GRY, round(size * 0.8))
    return im


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    im13, im12 = load(src / '13.jpg'), load(src / '12.jpg')

    a = draw(im13, BOX13, (500, 1150, 2700, 2500), 0.7, 40, TAG13)
    a.save(out / 'car_overview.jpg', quality=88)
    b = draw(im12, BOX12, (1250, 1250, 1950, 1850), 1.6, 40)
    b.save(out / 'car_esp32_mpu.jpg', quality=88)
    for p in ('car_overview.jpg', 'car_esp32_mpu.jpg'):
        print(p, Image.open(out / p).size)


if __name__ == '__main__':
    main()
