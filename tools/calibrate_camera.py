"""相機內參校正（棋盤格，OpenCV）。結果合併寫入 phone/phone_camera.yaml，phone_bridge 會改用校正值。

兩種輸入：
  pixi run python tools/calibrate_camera.py --images <資料夾>             # 已拍好的照片
  pixi run python tools/calibrate_camera.py --topic /camera/image_raw     # 手機串流中即時收集（phone_bridge 要在跑）

即時收集時，偵測到棋盤格、且與已收集的姿態差夠多才收（避免收一堆幾乎相同的畫面）。
拿著棋盤格（或拿手機對著螢幕上的棋盤格）在畫面各處、不同距離、不同傾斜角度慢慢移動。

棋盤格：--cols / --rows 是「內角點」數（例如 10×7 格的棋盤是 9×6 內角點），--square 是格子邊長（公尺）。
可以用 --make-board 產生一張 A4 棋盤格 PNG（300 dpi）列印；印好後實際量格子邊長再填 --square。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)


def board_points(cols: int, rows: int, square: float) -> np.ndarray:
    obj = np.zeros((rows * cols, 3), np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square
    return obj


def detect(gray: np.ndarray, cols: int, rows: int) -> np.ndarray | None:
    ok, corners = cv2.findChessboardCorners(gray, (cols, rows),
                                            cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        return None
    return cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), CRITERIA)


def pose_signature(corners: np.ndarray, width: int, height: int) -> np.ndarray:
    """畫面中的位置、大小、傾斜（用角點的外框估計），判斷新的一張夠不夠不同。"""
    c = corners.reshape(-1, 2)
    center = c.mean(axis=0) / [width, height]
    size = np.sqrt(cv2.contourArea(cv2.convexHull(c.astype(np.float32))) / (width * height))
    span = (c.max(axis=0) - c.min(axis=0)) / [width, height]
    return np.array([*center, size, span[0] / max(span[1], 1e-6) / 2])


def calibrate(corners_list: list[np.ndarray], cols: int, rows: int, square: float, size: tuple[int, int]) -> dict:
    obj = board_points(cols, rows, square)
    rms, k, dist, rvecs, tvecs = cv2.calibrateCamera([obj] * len(corners_list), corners_list, size, None, None)
    per_view = []
    for c, r, t in zip(corners_list, rvecs, tvecs):
        proj, _ = cv2.projectPoints(obj, r, t, k, dist)
        per_view.append(float(np.sqrt(np.mean(np.sum((proj - c) ** 2, axis=2)))))
    return {"width": size[0], "height": size[1], "fx": float(k[0, 0]), "fy": float(k[1, 1]),
            "cx": float(k[0, 2]), "cy": float(k[1, 2]), "distortion": [float(v) for v in dist.ravel()[:5]],
            "rms_px": float(rms), "views": len(corners_list), "worst_view_px": max(per_view)}


def from_images(folder: Path, cols: int, rows: int) -> tuple[list[np.ndarray], tuple[int, int]]:
    corners_list, size = [], None
    for path in sorted(p for p in folder.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")):
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        if size is None:
            size = (gray.shape[1], gray.shape[0])
        elif size != (gray.shape[1], gray.shape[0]):
            print(f"略過 {path.name}：解析度不同")
            continue
        c = detect(gray, cols, rows)
        print(f"{path.name}：{'找到' if c is not None else '沒找到'}棋盤格")
        if c is not None:
            corners_list.append(c)
    return corners_list, size


def from_topic(topic: str, cols: int, rows: int, count: int, min_diff: float) -> tuple[list[np.ndarray], tuple[int, int]]:
    import rclpy
    from sensor_msgs.msg import Image

    rclpy.init()
    node = rclpy.create_node("calibrate_camera")
    latest = {}
    node.create_subscription(Image, topic, lambda m: latest.__setitem__("msg", m), 2)
    corners_list, sigs, size = [], [], None
    print(f"從 {topic} 收集 {count} 張（Ctrl+C 提早結束並用目前收集到的計算）")
    try:
        while len(corners_list) < count:
            rclpy.spin_once(node, timeout_sec=0.1)
            msg = latest.pop("msg", None)
            if msg is None:
                continue
            img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, : msg.width * 3]
            gray = cv2.cvtColor(img.reshape(msg.height, msg.width, 3), cv2.COLOR_RGB2GRAY)
            size = (msg.width, msg.height)
            c = detect(gray, cols, rows)
            if c is None:
                continue
            sig = pose_signature(c, *size)
            if sigs and min(np.linalg.norm(sig - s) for s in sigs) < min_diff:
                continue
            corners_list.append(c)
            sigs.append(sig)
            print(f"  收集 {len(corners_list)}/{count}")
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()
    return corners_list, size


def make_board(path: Path, cols: int, rows: int, square_mm: float) -> None:
    dpi = 300
    px = int(round(square_mm / 25.4 * dpi))
    w, h = (cols + 1) * px, (rows + 1) * px
    a4 = (int(210 / 25.4 * dpi), int(297 / 25.4 * dpi))
    if w > a4[0]:
        a4 = a4[::-1]   # 直式放不下就用橫式
    page = np.full((a4[1], a4[0]), 255, np.uint8)
    if w > a4[0] or h > a4[1]:
        raise SystemExit(f"{cols + 1}×{rows + 1} 格、每格 {square_mm} mm 放不進 A4")
    ox, oy = (a4[0] - w) // 2, (a4[1] - h) // 2
    for i in range(rows + 1):
        for j in range(cols + 1):
            if (i + j) % 2 == 0:
                page[oy + i * px: oy + (i + 1) * px, ox + j * px: ox + (j + 1) * px] = 0
    # 寫入 300 dpi 資訊並另存 PDF：沒有 DPI 資訊時，看圖軟體按「實際大小」列印會把尺寸算錯
    from PIL import Image as PilImage
    img = PilImage.fromarray(page)
    img.save(path, dpi=(dpi, dpi))
    img.save(path.with_suffix(".pdf"), resolution=dpi)
    print(f"{path}、{path.with_suffix('.pdf').name}：{cols}×{rows} 內角點、每格 {square_mm} mm"
          f"（建議印 PDF，選「實際大小 / 100%」，印好量一下）")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--topic")
    parser.add_argument("--cols", type=int, default=9)
    parser.add_argument("--rows", type=int, default=6)
    parser.add_argument("--square", type=float, default=0.025, help="格子邊長（公尺）")
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--min-diff", type=float, default=0.08, help="即時收集時與已收集姿態的最小差異")
    parser.add_argument("--out", type=Path, default=ROOT / "phone" / "phone_camera.yaml")
    parser.add_argument("--make-board", type=Path, help="產生 A4 棋盤格 PNG 後結束")
    args = parser.parse_args()
    if args.make_board:
        make_board(args.make_board, args.cols, args.rows, args.square * 1000)
        return 0
    if args.images:
        corners_list, size = from_images(args.images, args.cols, args.rows)
    elif args.topic:
        corners_list, size = from_topic(args.topic, args.cols, args.rows, args.count, args.min_diff)
    else:
        parser.error("需要 --images 或 --topic")
    if len(corners_list) < 10:
        print(f"只有 {len(corners_list)} 張找到棋盤格，至少要 10 張", file=sys.stderr)
        return 1
    result = calibrate(corners_list, args.cols, args.rows, args.square, size)
    print(json.dumps(result, indent=2))
    if result["rms_px"] > 1.0:
        print("重投影誤差 > 1 px：檢查棋盤格是否平整、--square 是否正確、畫面是否模糊", file=sys.stderr)
    cfg = yaml.safe_load(args.out.read_text(encoding="utf-8")) if args.out.exists() else {}
    cfg.update({k: result[k] for k in ("width", "height", "fx", "fy", "cx", "cy", "distortion")})
    cfg["calibration"] = {"rms_px": round(result["rms_px"], 3), "views": result["views"]}
    args.out.write_text("# 手機相機內參（tools/calibrate_camera.py 產生）與相機 → IMU 外參\n"
                        + yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"已寫入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
