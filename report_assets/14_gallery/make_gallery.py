"""把更新紀錄裡出現過的 2D 地圖用同一種畫法重畫，並複製紀錄提到、只存在 outputs/ 的地圖圖片。

用法（在 repo 根目錄）：
  pixi run python report_assets/14_gallery/make_gallery.py

輸出到 report_assets/14_gallery/：
  maps/<編號>_<名稱>.png   每張地圖單獨一張（同一比例：每公尺 40 px，1 m 比例尺）
  sheet_real.png / sheet_sim.png   全部地圖縮圖總表
  from_outputs/            紀錄裡提到、原本只在 outputs/ 的圖（原檔複製）
  maps.json                每張地圖的來源、紀錄編號與格子統計
畫法：
  map.npz（logodds）：>= 0.6 障礙（黑）、<= -0.6 空地（白）、其餘沒看過（灰），同 tools/eval_map_vs_scan.py。
  map.pgm（map_saver trinary）：0 障礙、254 空地、205 沒看過。
  每張只裁到「看過的格子」外框再外加 0.5 m。
每筆的紀錄編號由本程式檢查：紀錄檔裡要找得到該名稱（找不到會印出警告）。
"""
import json
import re
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm
from PIL import Image

fm.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams["font.family"] = "Noto Sans CJK JP"

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "report_assets/14_gallery"
UPD = ROOT / "docs/updates"
R = "outputs/real"

# (名稱, 路徑, 日期, 類別, 紀錄中要找的字串, 說明)
MAPS = [
    ("1124_best_A", f"{R}/auto1124_20261124_184520/offline_map/best_A", "11-24", "real", "best_{A,B,C}", "11-24 錄影離線重跑，設定 A"),
    ("1124_best_B", f"{R}/auto1124_20261124_184520/offline_map/best_B", "11-24", "real", "best_{A,B,C}", "11-24 錄影離線重跑，設定 B"),
    ("1124_best_C", f"{R}/auto1124_20261124_184520/offline_map/best_C", "11-24", "real", "best_{A,B,C}", "11-24 錄影離線重跑，設定 C"),
    ("1202_r2_live", f"{R}/calib1202_20261202_204955/offline_map/r2_live", "12-02", "real", "r2_live", "12-02 第 2 段錄影離線重跑"),
    ("1202_r2_r25", f"{R}/calib1202_20261202_204955/offline_map/r2_r25", "12-02", "real", "r2_r25", "12-02 第 2 段錄影離線重跑"),
    ("1202_r2_full", f"{R}/calib1202_20261202_204955/offline_map/r2_full", "12-02", "real", "r2_full", "12-02 第 2 段錄影離線重跑"),
    ("1202_r2_full_vio", f"{R}/calib1202_20261202_204955/offline_map/r2_full_vio", "12-02", "real", "r2_full_vio", "12-02 第 2 段錄影離線重跑"),
    ("1202_r3_full", f"{R}/calib1202_20261202_204955/offline_map/r3_full", "12-02", "real", "r3_full", "12-02 第 3 段錄影，迴環修正前"),
    ("1202_r3_loop081", f"{R}/calib1202_20261202_204955/offline_map/r3_loop081", "12-02", "real", "r3_loop081", "12-02 第 3 段錄影，外觀迴環（081）"),
    ("1202_r3_loop081d", f"{R}/calib1202_20261202_204955/offline_map/r3_loop081d", "12-02", "real", "r3_loop081d", "12-02 第 3 段錄影，外觀迴環（081 d 版）"),
    ("1202_r3_082", f"{R}/calib1202_20261202_204955/offline_map/r3_082", "12-02", "real", "r3_082", "12-02 第 3 段錄影，082 設定"),
    ("1208_A_stu_floor", f"{R}/tags1208rec_20261208_150929/offline_map/A_stu_floor", "12-08", "real", "A_stu_floor", "12-08 貼紙錄影，學生深度＋地板校正"),
    ("1208_D_da3_vio", f"{R}/tags1208rec_20261208_150929/offline_map/D_da3_vio", "12-08", "real", "D_da3_vio", "12-08 貼紙錄影，DA3 深度"),
    ("1208_E_default089", f"{R}/tags1208rec_20261208_150929/offline_map/E_default089", "12-08", "real", "E_default089", "12-08 貼紙錄影，089 預設"),
    ("1208_full093", "outputs/day_1208/mappkg_full093", "12-08", "real", "mappkg_full093", "12-08 實車錄影重播存的地圖包"),
    ("1216_ip14", "outputs/day_1216/mappkg_ip14", "12-16", "real", "mappkg_ip14", "12-16 建圖圈"),
    ("1216_ip14b", "outputs/day_1216/mappkg_ip14b", "12-16", "real", "mappkg_ip14b", "12-16 建圖圈＋探索"),
    ("1216_ip14b_cleared", "outputs/day_1216/mappkg_ip14b_cleared", "12-16", "real", "mappkg_ip14b_cleared", "12-16 ip14b 走過的路再清一次"),
    ("1216_2005", "outputs/maps/map_1216_2005", "12-16", "real", "map_1216_2005", "12-16 實車建圖"),
    ("1216_2005_fixed", "outputs/maps/map_1216_2005_fixed", "12-16", "real", "map_1216_2005_fixed", "12-16 地圖修正後"),
    ("1217_1638", "outputs/maps/map_1217_1638", "12-17", "real", "map_1217_1638", "12-17 建圖（途中 VIO 重啟）"),
    ("1217_1701", "outputs/maps/map_1217_1701", "12-17", "real", "map_1217_1701", "12-17 實車建圖"),
    ("1217_1701_scan_180638", "outputs/maps/map_1217_1701_scan_1217_180638", "12-17", "real", "map_1217_1701_scan_1217_180638", "1701 地圖載入後補掃"),
    ("1217_1701_scan_192029", "outputs/maps/map_1217_1701_scan_1217_192029", "12-17", "real", "map_1217_1701_scan_1217_192029", "1701 地圖補掃（報告主圖）"),
    ("1217_1701_scan_202547", "outputs/maps/map_1217_1701_scan_1217_202547", "12-17", "real", "map_1217_1701_scan_1217_202547", "1701 地圖補掃"),
    ("1217_1741", "outputs/maps/map_1217_1741", "12-17", "real", "map_1217_1741", "12-17 沿左牆自動建圖"),
    ("sim_s42", "outputs/day_1208/mappkg_s42", "12-08", "sim", "mappkg_s42", "模擬 seed 42 建圖圈"),
    ("sim_pkg104_s42", "outputs/day_1208/pkg104_s42", "12-09", "sim", "pkg104_s42", "模擬 seed 42 探索後"),
    ("sim_rs9", "outputs/day_1208/mappkg_rs9", "12-10", "sim", "mappkg_rs9", "模擬實際場地（realsim）"),
    ("sim_rs12a", "outputs/day_1208/mappkg_rs12a", "12-10", "sim", "mappkg_rs12a", "模擬實際場地（realsim）"),
]

# 紀錄裡提到、只存在 outputs/ 的地圖圖片
COPY = [
    (f"{R}/full090_20261208_161934/live_map_raw_1.5.png", "1208_full090_live_map_raw.png"),
    (f"{R}/full090_20261208_161934/live_map_loop_1.5.png", "1208_full090_live_map_loop.png"),
    ("outputs/offmap_1202/r3_full_vs_loop081d.png", "1202_r3_full_vs_loop081d.png"),
    ("outputs/day_1216/map_correction.png", "1216_map_correction.png"),
    ("outputs/analysis_1216/map_compare_138.png", "1216_map_compare_138.png"),
    ("outputs/analysis_1218/montage.png", "1218_montage.png"),
]

GRAY = 0.62
PX_PER_M = 40


def records_for(key):
    # 名稱後面不能接英數或底線（避免 r2_full 也算到 r2_full_vio），
    # 但可以接 _2026…（建圖錄影資料夾 new_map_1217_1741_20261217_210911 這種寫法）
    pat = re.compile(re.escape(key) + r"(?![A-Za-z0-9]|_(?!20\d\d))")
    hits = []
    for p in sorted(UPD.glob("*.md")):
        if pat.search(p.read_text(encoding="utf-8")):
            hits.append(p.name.split("_")[1])
    return sorted(set(hits))


def load(path):
    d = ROOT / path
    if (d / "map.npz").exists():
        z = np.load(d / "map.npz")
        lo = z["logodds"]
        res = float(z["resolution"])
        ox, oy = [float(v) for v in z["origin_xy"]]
        state = np.full(lo.shape, 1, np.int8)  # 0 障礙 1 沒看過 2 空地
        state[lo >= 0.6] = 0
        state[lo <= -0.6] = 2
        return state, res, (ox, oy), "map.npz"
    import yaml
    y = yaml.safe_load((d / "map.yaml").read_text())
    im = np.array(Image.open(d / y["image"]))[::-1]  # 列 0 改成 y 最小
    state = np.full(im.shape, 1, np.int8)
    state[im == 0] = 0
    state[im == 254] = 2
    return state, float(y["resolution"]), (float(y["origin"][0]), float(y["origin"][1])), "map.pgm"


def crop(state, res, origin, pad_m=0.5):
    seen = np.argwhere(state != 1)
    if len(seen) == 0:
        return state, origin
    (r0, c0), (r1, c1) = seen.min(0), seen.max(0)
    p = int(round(pad_m / res))
    r0, c0 = max(r0 - p, 0), max(c0 - p, 0)
    r1, c1 = min(r1 + p, state.shape[0] - 1), min(c1 + p, state.shape[1] - 1)
    return state[r0:r1 + 1, c0:c1 + 1], (origin[0] + c0 * res, origin[1] + r0 * res)


def to_rgb(s):
    rgb = np.empty(s.shape + (3,))
    rgb[s == 0] = 0.0
    rgb[s == 1] = GRAY
    rgb[s == 2] = 1.0
    return rgb


def draw(ax, s, res, org, title, size_font=11):
    h, w = s.shape
    ext = [org[0], org[0] + w * res, org[1], org[1] + h * res]
    ax.imshow(to_rgb(s), origin="lower", extent=ext, interpolation="nearest")
    bx, by = ext[0] + 0.3, ext[2] + 0.3
    ax.plot([bx, bx + 1], [by, by], color="#D9661F", lw=3)
    ax.text(bx + 0.5, by + 0.12, "1 m", ha="center", va="bottom", color="#D9661F", fontsize=size_font - 2)
    ax.set_title(title, fontsize=size_font)
    ax.set_xticks([]); ax.set_yticks([])


def main():
    (OUT / "maps").mkdir(parents=True, exist_ok=True)
    (OUT / "from_outputs").mkdir(exist_ok=True)
    info, loaded = [], []
    for i, (name, path, date, kind, key, note) in enumerate(MAPS, 1):
        recs = records_for(key)
        if not recs:
            print("警告：紀錄裡找不到", key)
        s, res, org, fmt = load(path)
        s, org = crop(s, res, org)
        cell = res * res
        st = dict(no=i, name=name, path=path, format=fmt, date=date, kind=kind, records=recs, note=note,
                  width_m=round(s.shape[1] * res, 2), height_m=round(s.shape[0] * res, 2),
                  occupied_m2=round(float((s == 0).sum()) * cell, 1), free_m2=round(float((s == 2).sum()) * cell, 1))
        info.append(st)
        loaded.append((s, res, org))
        h, w = s.shape
        rtxt = "、".join(recs) if len(recs) <= 4 else "、".join(recs[:4]) + f" 等 {len(recs)} 筆（全部見 maps.json）"
        # 地圖本身每公尺 40 px；圖寬至少 5 吋，放得下兩行標題
        fw, fh = w * res * PX_PER_M / 100, h * res * PX_PER_M / 100
        fig = plt.figure(figsize=(max(fw + 0.4, 5.0), fh + 1.0), dpi=100)
        ax = fig.add_axes([(1 - fw / fig.get_figwidth()) / 2, 0.2 / fig.get_figheight(), fw / fig.get_figwidth(), fh / fig.get_figheight()])
        draw(ax, s, res, org, f"{i:02d}　{name}\n{date}　紀錄 {rtxt}", 11)
        fig.savefig(OUT / "maps" / f"{i:02d}_{name}.png")
        plt.close(fig)
        print(f"{i:02d} {name}: {st['width_m']}×{st['height_m']} m, 障礙 {st['occupied_m2']} m², 空地 {st['free_m2']} m², 紀錄 {recs}")

    for kind, fname, ncol in (("real", "sheet_real.png", 6), ("sim", "sheet_sim.png", 4)):
        idx = [k for k, m in enumerate(info) if m["kind"] == kind]
        span = max(max(loaded[k][0].shape) * loaded[k][1] for k in idx)  # 共用同一比例
        nrow = -(-len(idx) // ncol)
        fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 3.2, nrow * 3.8), dpi=110, squeeze=False)
        for a in axes.flat:
            a.axis("off")
        for a, k in zip(axes.flat, idx):
            s, res, org = loaded[k]
            a.axis("on")
            rc = info[k]["records"]
            rtxt = "、".join(rc) if len(rc) <= 3 else "、".join(rc[:3]) + f" 等 {len(rc)} 筆"
            draw(a, s, res, org, f"{info[k]['no']:02d} {info[k]['name']}\n{info[k]['date']}　紀錄 {rtxt}", 10)
            cx, cy = org[0] + s.shape[1] * res / 2, org[1] + s.shape[0] * res / 2
            a.set_xlim(cx - span / 2, cx + span / 2); a.set_ylim(cy - span / 2, cy + span / 2)
            a.set_facecolor((GRAY, GRAY, GRAY))
        title = "實車 2D 地圖總表" if kind == "real" else "模擬 2D 地圖總表"
        fig.suptitle(f"{title}（每格同一比例，邊長 {span:.1f} m；黑：障礙、白：空地、灰：沒看過）", fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, 1 - 0.55 / fig.get_figheight()], h_pad=1.5)
        fig.savefig(OUT / fname)
        plt.close(fig)

    for src, dst in COPY:
        shutil.copy2(ROOT / src, OUT / "from_outputs" / dst)
    (OUT / "maps.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = ["# 2D 地圖清單（由 make_gallery.py 產生，不要手改）", "",
             "面積是地圖格子數 × 0.05² m²，是系統估計值；寬高是看過的格子外框再外加 0.5 m。", ""]
    for kind, head in (("real", "實車"), ("sim", "模擬")):
        lines += [f"## {head}", "", "| 編號 | 圖 | 日期 | 說明 | 來源 | 寬 × 高 (m) | 障礙 m² | 空地 m² | 紀錄 |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for m in info:
            if m["kind"] != kind:
                continue
            f = f"maps/{m['no']:02d}_{m['name']}.png"
            lines.append(f"| {m['no']:02d} | [{m['name']}]({f}) | {m['date']} | {m['note']} | `{m['path']}`（{m['format']}） | "
                         f"{m['width_m']} × {m['height_m']} | {m['occupied_m2']} | {m['free_m2']} | {'、'.join(m['records'])} |")
        lines.append("")
    (OUT / "地圖清單.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
