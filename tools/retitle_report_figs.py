"""報告用圖的標題後製：裁掉舊標題與圖邊小字備註，上方加一段完整的標題。

用法（在 repo 根目錄）：
  pixi run python tools/plot_real_nav.py --plain outputs/fig_review/src/real_nav_1216.png
  pixi run python report_assets/12_env/make_lab_scan_fig.py outputs/lab_scan/plan outputs/lab_scan/eval outputs/fig_review/src --plain
  pixi run python tools/make_simple_figs.py outputs/fig_review/src
  python3 tools/retitle_report_figs.py [輸出資料夾，預設 outputs/fig_review]

讀 report_assets/ 的現有圖（或 src 指定的重畫版），不改原檔；輸出到 outputs/（不進 git），組員看過再換進報告。
每張圖的處理寫在 FIGS：
  src：重畫版的檔名（在 outputs/fig_review/src/；沒有就用 report_assets/<file>）；
  crop：保留範圍（原圖像素），去掉舊標題與底部備註；white：裁切前塗白的範圍（側邊備註、圖例裡的日期）；
  relabel：子圖小標換成中文；labels：在標題下加子圖名稱；
  wpx：報告裡這張圖的寬度（build_report.js 的 F() 第三個參數，預設 600）；
  title：新標題，不寫日期；拿掉的備註列在 removed。
標題排版：中文微軟正黑體（沒有就用 Noto Sans CJK TC）、英數 Times New Roman（沒有就用 Liberation Serif，等寬），
字級換算成報告內文的 12 pt：字高 = 16 px × 圖寬 ÷ wpx；行距 1.5 倍；多行時整塊置中、行內靠左。
正式字型可放在 paper/fonts/msjh.ttc、paper/fonts/times.ttf（paper/ 不進 git）。
"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "report_assets"
SRC = ROOT / "outputs/fig_review/src"
CJK = [(ROOT / "paper/fonts/msjh.ttc", 0), (Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"), 3)]   # 3 = Noto Sans CJK TC
TIMES = [ROOT / "paper/fonts/times.ttf", Path("/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf")]
SYMBOL = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"   # ■ ★ ● 這類符號
SYMBOLS = set("■□●○★☆✖◆")

FIGS = [
    dict(file="10_process/A_建圖流程時間軸.png", crop=(0, 68, 2400, 1272), white=[(1960, 890, 2400, 1000)],
         title="實車建圖一圈的流程：每一列依序是車上畫面、DA3 單目深度（紅近、藍遠，0.2–4 m）、VIO 軌跡與修正前的佔據格地圖（白＝可走、黑＝障礙、灰＝沒看過）；右側是迴環修正後的地圖",
         removed="右側紅字：回到起點時漂移 0.40 m；第 249 s 開始修正，2.2 s 完成；用 1139 張深度重畫整張地圖。底部小字：修正前的地圖每張深度照當下 VIO 位姿畫上去。"),
    dict(file="10_process/B_地圖與畫面對照.png", crop=(0, 50, 2400, 1284),
         title="迴環修正後的地圖與沿途車上畫面：路線顏色代表建圖經過的時間，編號 1–4 對應左側四張畫面；右側是起點附近修正前後的放大（■ 起點、× 終點）",
         removed="底部小字：實車繞房間一圈；位置是系統估計值（沒有外部真值）。修正前後的地圖用同一批 1139 張深度重建。"),
    dict(file="7_diagrams/system_dataflow.png", crop=(0, 80, 3060, 1870), white=[(2200, 1770, 3060, 1830)],
         title="實車系統資料流（橘：車上硬體；灰：橋接節點；藍：定位；綠：建圖與導航；粉紅：安全監控；紫：操作介面；紅線：控制指令；虛線：監控）",
         removed="右下角圖例小字，已併入標題。"),
    dict(file="12_env/timing_sequence.png", src="timing_simple.png",
         title="實車資料時序：相機 15 Hz、定位 38 Hz、單目深度 4.8 Hz、控制指令 20 Hz；影像傳到電腦約 56 ms 為錄影量測，DA3 每張約 50 ms 為模擬量測",
         removed="重畫成精簡版（tools/make_simple_figs.py）：原本 8 條，拿掉 ESP32 IMU（約 200 Hz）、佔據格建圖（1 Hz）、vio_guard（Nav2 指令到放行中位 1.8 ms）、esp32_bridge（ESP32 超過 300 ms 沒收到就停車），以及「位姿輸出晚於時間戳中位 43 ms」。"),
    dict(file="7_diagrams/system_workflow.png", crop=(0, 90, 2040, 2380), wpx=400,
         title="操作流程（網頁啟動）：建新地圖走左邊，載入舊地圖走右邊，兩條都接到導航；任何階段 VIO 異常或感測資料停住都會停車等待",
         removed=""),
    dict(file="10_process/C_模式運作矩陣.png", src="mode_matrix_simple.png",
         title="各運作狀態啟用的模組（深藍：運作；淺藍：部分運作；灰：不運作）",
         removed="重畫成精簡版：建圖圈與迴環修正合成「建新地圖」；拿掉自動補掃、只錄影＋自動駕駛兩欄，以及一直開著的手機相機＋IMU、只在看畫面模式用的看畫面模型兩列；格子裡的說明字（邊開邊畫、整張重畫、鎖住＋即時更新、回滾 5 s 等）拿掉。"),
    dict(file="12_env/lab_map_obstacles.png", crop=(0, 50, 1500, 1200),
         title="實驗室地圖與主要障礙區域 O1–O4（系統估計；已知範圍 10.0 × 7.9 m；黑＝障礙、白＝空地、灰＝沒看過；紅星：出發點）",
         removed=""),
    dict(file="12_env/lab_scan_topview.png", src="lab_scan_topview.png",
         title="實驗室俯視圖",
         removed="（照組員先前要求，這張只寫「實驗室俯視圖」。）"),
    dict(file="5_charts/01_sim_openvins_vs_orbslam3.png",
         title="模擬：OpenVINS 與 ORB-SLAM3（即時輸出）在 5 種情境的軌跡誤差 ATE（左，越小越好）與有定位輸出的時間比例（右，越大越好）",
         removed=""),
    dict(file="10_process/D_定位速度與誤差.png", src="loc_compare_simple.png",
         title="定位方法比較（模擬，紀錄 058）：5 種做法在強／弱運動激勵下的軌跡誤差 ATE，名稱下方為每張影像的處理時間",
         removed="重畫成精簡版：改成長條圖，只畫 3 個場景的平均（原本另有各場景的小點）。原備註：雙目與編碼器需要加硬體，只當對照組；模擬的乾淨影像（不是手機畫質）。"),
    dict(file="5_charts/08_real_depth_error.png", src="08_real_depth_error.png",
         title="實車貼紙量距（11 張貼紙、732 個樣本，紀錄 089）：三種深度做法在各距離區間的估計誤差中位數",
         removed="重畫（tools/make_report_figures.py fig08）：圖例「學生模型 + 地板校正（12-02 用的）」改成「專題模型 + 地板校正」。"),
    dict(file="2_mapping/real_1202_map_before_vs_after.png", wpx=520,
         title="實車：迴環修正前（左，紅線為 VIO 軌跡）與修正後（右，紅線為修正後軌跡）的地圖",
         labels=[(250, "修正前"), (750, "修正後")], removed=""),
    dict(file="2_mapping/1216_地圖校正四版本.png", wpx=560,
         relabel=[((40, 28, 545, 64), "不修正"), ((570, 30, 1070, 62), "迴環修正"),
                  ((1110, 30, 1610, 62), "迴環修正＋逐張清除走過的路"), ((1640, 30, 2150, 62), "迴環修正＋最後再清一次走過的路")],
         title="第二次建圖的四個版本（離線重建，紀錄 130）：紅線為走過的位置，綠星為出發點；黑＝障礙、白＝空地、灰＝沒看過",
         removed="子圖小標原本是英文。"),
    dict(file="12_env/map_vs_scan_overlay.png", src="map_vs_scan_overlay.png",
         title="地圖對齊 Polycam 掃描平面圖後的疊圖（地圖縮放 0.887、旋轉 93.8°）",
         removed="重畫：圖例字放大、改成單欄；圖例中的括號備註（對照俯視圖多在桌子範圍）拿掉。"),
    dict(file="2_mapping/1217_沿左牆路線.png", wpx=320,
         title="沿左牆自動建圖的行駛路線（藍線：行駛軌跡；綠點：開始記錄的位置；紅點：停車處；黑＝障礙、白＝空地、灰＝沒看過）",
         removed="綠點比實際起步晚約 15 s（report_assets/實車測試_2026-12-17.md）。"),
    dict(file="3_trajectory/real_nav_1216.png", src="real_nav_1216.png",
         title="實車自主導航 4 個目標的系統估計軌跡，線色與符號見右側圖例",
         removed="重畫：圖例字放大。原備註：出發位置不一定接在上一個目標後面，中間有遙控移動和重新定位；沒有定位真值。"),
    dict(file="new/lingbot_cloud.png", src="lingbot_cloud.png",
         title="LingBot-MAP 離線重建的彩色點雲（舊版系統）：左為俯視、右為斜視，約 1091 萬點（原始 3.24 億點每 20 點取 1）",
         removed="新圖（tools/plot_lingbot_cloud.py）。LingBot-MAP 的尺度沒有驗證過（更新紀錄 011），所以不畫公尺刻度。"),
    dict(file="new/astar_plan.png", src="astar_plan_1216.png",
         title="佔據格地圖上的 A* 全域路徑：實車導航 4 個目標出發時 Nav2 規劃的路徑，括號內為路徑長度；黑＝障礙、白＝空地、灰＝沒看過",
         removed="新圖（tools/plot_astar_plan.py）：讀實車導航錄影的 /plan（NavFn，use_astar: true），每個目標取出發時的第一條。"),
]


def first(paths):
    for p in paths:
        q = p[0] if isinstance(p, tuple) else p
        if Path(q).exists():
            return p
    raise FileNotFoundError(paths)


def fonts(px):
    kp, kidx = first(CJK)
    return dict(cjk=ImageFont.truetype(str(kp), px, index=kidx),
                lat=ImageFont.truetype(str(first(TIMES)), px),
                sym=ImageFont.truetype(SYMBOL, max(1, int(px * 0.8)), index=3))


def kind(ch):
    if ch in SYMBOLS:
        return "sym"
    if ch.isascii() or ch in "–×°±²":
        return "lat"
    return "cjk"


NO_START = set("、，。；：）」』！？％%")   # 不放在行首
NO_END = set("（「『")                   # 不放在行尾


def tokens(text):
    """英數字串（含 . - – _ ×）不拆開；其餘一字一個。"""
    out, cur = [], ""
    for ch in text:
        if (ch.isascii() and (ch.isalnum() or ch in ".-_/")) or ch in "–×°":
            cur += ch
        else:
            if cur:
                out.append(cur); cur = ""
            out.append(ch)
    if cur:
        out.append(cur)
    return out


def width(s, F):
    return sum(F[kind(c)].getlength(c) for c in s)


def wrap(text, F, maxw):
    lines, cur = [], ""
    for t in tokens(text):
        if width(cur + t, F) > maxw and cur.strip():
            if t[0] in NO_START:
                cur += t; continue
            carry = ""
            while cur and cur[-1] in NO_END:
                carry = cur[-1] + carry; cur = cur[:-1]
            lines.append(cur.rstrip()); cur = carry + t.lstrip()
        else:
            cur += t
    if cur:
        lines.append(cur.rstrip())
    return lines


def draw_line(d, x, y, s, F):
    """逐字換字型，基線對齊到中文字型。"""
    base = F["cjk"].getmetrics()[0]
    for c in s:
        f = F[kind(c)]
        d.text((x, y + base - f.getmetrics()[0]), c, font=f, fill="black")
        x += f.getlength(c)


def process(spec, out):
    src = SRC / spec["src"] if spec.get("src") else A / spec["file"]
    im = Image.open(src).convert("RGB")
    d = ImageDraw.Draw(im)
    for box in spec.get("white", []):
        d.rectangle(box, fill="white")
    for box, txt in spec.get("relabel", []):
        d.rectangle(box, fill="white")
        F = fonts(int((box[3] - box[1]) * 0.9))
        draw_line(d, (box[0] + box[2] - width(txt, F)) / 2, box[1], txt, F)
    if spec.get("crop"):
        im = im.crop(spec["crop"])
    W = im.width
    px = round(16 * W / spec.get("wpx", 600))   # 報告內文 12 pt = 16 px（96 dpi）
    F = fonts(px)
    margin = int(px * 1.2)
    lines = wrap(spec["title"], F, W - 2 * margin)
    lh = int(px * 1.5)
    block = max(width(ln, F) for ln in lines)
    lab_h = int(px * 1.6) if spec.get("labels") else 0
    top = int(px * 0.8) + lh * len(lines) + int(px * 0.6) + lab_h
    canvas = Image.new("RGB", (W, im.height + top), "white")
    canvas.paste(im, (0, top))
    c = ImageDraw.Draw(canvas)
    y = int(px * 0.8)
    for ln in lines:
        x = (W - block) / 2 if len(lines) > 1 else (W - width(ln, F)) / 2
        draw_line(c, x, y, ln, F)
        y += lh
    for x, txt in spec.get("labels", []):
        draw_line(c, x - width(txt, F) / 2, top - lab_h + int(px * 0.2), txt, F)
    dst = out / spec["file"].replace("/", "__")
    canvas.save(dst)
    return dst.name, canvas.size, len(lines), px


def main():
    out = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "outputs/fig_review")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in FIGS:
        name, size, n, px = process(s, out)
        rows.append(dict(src=s["file"], redrawn=s.get("src", ""), out=name, size=size, title_lines=n, title_px=px,
                         title=s["title"], removed=s.get("removed", "")))
        print(name, size, f"標題 {n} 行、字高 {px} px")
    (out / "changes.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
