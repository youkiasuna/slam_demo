"""專題報告簡報（台科大版型，20 頁）。版型背景取自以該範本製作的 PDF，不是原始 format.ppt。

需要 python-pptx（專案的 pixi 環境沒有，在別的環境跑）；先跑 pixi run python tools/plot_deck_figs.py。

  python tools/make_ntust_deck.py     # 輸出 report_assets/9_slides/專題報告.pptx
"""
import re
from pathlib import Path

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "report_assets"
FIGS = ROOT / "outputs/deck_figs"
OUT = ASSETS / "9_slides/專題報告.pptx"

BLACK, NAVY, RED = RGBColor(0, 0, 0), RGBColor(0x1F, 0x2F, 0x7A), RGBColor(0xC0, 0x1F, 0x1F)
WHITE, BLUE, ORANGE = RGBColor(255, 255, 255), RGBColor(0x28, 0x78, 0xD6), RGBColor(0xEB, 0x68, 0x34)
LIGHT = RGBColor(0xEA, 0xEE, 0xF8)
EA_FONT = "微軟正黑體"
LEFT_X, LEFT_W = 0.3, 3.75          # 左欄文字
FIG_X, FIG_W = 4.15, 5.6            # 右欄圖
TOP, BOTTOM = 1.3, 5.25             # 內容區上下緣（之下放圖說，再之下是校徽與頁碼）


# ---------- 母片 ----------
def el(tag: str, **attrs):
    e = etree.Element(qn(tag))
    for k, v in attrs.items():
        e.set(k, str(v))
    return e


def sub(parent, tag: str, **attrs):
    e = el(tag, **attrs)
    parent.append(e)
    return e


def set_theme_fonts(prs) -> None:
    master = prs.slide_master.part
    theme = master.part_related_by(RT.THEME)
    root = etree.fromstring(theme.blob)
    for kind in ("a:majorFont", "a:minorFont"):
        f = root.find(".//" + qn(kind))
        f.find(qn("a:latin")).set("typeface", "Arial")
        f.find(qn("a:ea")).set("typeface", EA_FONT)
        for s in f.findall(qn("a:font")):
            if s.get("script") == "Hant":
                s.set("typeface", EA_FONT)
    theme._blob = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)


def set_background(layout, image: Path) -> None:
    _, rid = layout.part.get_or_add_image_part(str(image))
    c_sld = layout._element.find(qn("p:cSld"))
    old = c_sld.find(qn("p:bg"))
    if old is not None:
        c_sld.remove(old)
    bg = el("p:bg")
    pr = sub(bg, "p:bgPr")
    fill = sub(pr, "a:blipFill", dpi=0, rotWithShape=1)
    blip = sub(fill, "a:blip")
    blip.set(qn("r:embed"), rid)
    sub(sub(fill, "a:stretch"), "a:fillRect")
    sub(pr, "a:effectLst")
    c_sld.insert(0, bg)


def list_style(shape, levels, align="l") -> None:
    """levels：每層 (pt, 項目符號, 左縮排 in, 懸掛 in, 段前 pt, 粗體, 顏色 hex)。"""
    body = shape._element.find(qn("p:txBody"))
    lst = body.find(qn("a:lstStyle"))
    for child in list(lst):
        lst.remove(child)
    for i, (size, char, mar, hang, before, bold, color) in enumerate(levels):
        p = sub(lst, f"a:lvl{i + 1}pPr", marL=int(Inches(mar)), indent=-int(Inches(hang)), algn=align)
        sub(sub(p, "a:spcBef"), "a:spcPts", val=before * 100)
        if char:
            sub(p, "a:buFont", typeface="Arial")
            sub(p, "a:buChar", char=char)
        else:
            sub(p, "a:buNone")
        r = sub(p, "a:defRPr", sz=size * 100, b=int(bold))
        sub(sub(r, "a:solidFill"), "a:srgbClr", val=color)
        sub(r, "a:latin", typeface="+mn-lt")
        sub(r, "a:ea", typeface="+mn-ea")


def place(shape, x, y, w, h, anchor=MSO_ANCHOR.TOP) -> None:
    shape.left, shape.top, shape.width, shape.height = Inches(x), Inches(y), Inches(w), Inches(h)
    tf = shape.text_frame
    tf.vertical_anchor, tf.word_wrap = anchor, True
    body = tf._txBody.find(qn("a:bodyPr"))
    for child in list(body):
        body.remove(child)
    sub(body, "a:noAutofit")


def add_page_number(layout, slide_w=10.0) -> None:
    box = el("p:sp")
    nv = sub(box, "p:nvSpPr")
    sub(nv, "p:cNvPr", id=90, name="PageNumber")
    sub(nv, "p:cNvSpPr", txBox=1)
    sub(nv, "p:nvPr", userDrawn=1)
    sp = sub(box, "p:spPr")
    xfrm = sub(sp, "a:xfrm")
    sub(xfrm, "a:off", x=int(Inches(slide_w - 1.1)), y=int(Inches(5.7)))
    sub(xfrm, "a:ext", cx=int(Inches(0.9)), cy=int(Inches(0.36)))
    sub(sub(sp, "a:prstGeom", prst="rect"), "a:avLst")
    tx = sub(box, "p:txBody")
    sub(tx, "a:bodyPr", wrap="none")
    sub(tx, "a:lstStyle")
    p = sub(tx, "a:p")
    sub(p, "a:pPr", algn="r")
    fld = sub(p, "a:fld", id="{B6F15528-21DE-4FAA-801E-634DDDAF4B2B}", type="slidenum")
    r = sub(fld, "a:rPr", lang="en-US", sz=1400)
    sub(sub(r, "a:solidFill"), "a:srgbClr", val="000000")
    sub(fld, "a:t").text = "1"
    layout.shapes._spTree.append(box)


def build_master(prs):
    set_theme_fonts(prs)
    ids = prs.slide_master._element.find(qn("p:sldLayoutIdLst"))
    layouts = list(prs.slide_layouts)
    cover, content, blank = layouts[0], layouts[1], layouts[6]
    for layout in layouts:
        if layout not in (cover, content, blank):
            prs.slide_layouts.remove(layout)
    assert len(ids) == 3
    for layout, name, image in ((cover, "封面", "cover.jpg"), (content, "內容頁", "content.jpg"),
                                (blank, "空白頁", "content.jpg")):
        layout._element.find(qn("p:cSld")).set("name", name)
        set_background(layout, ASSETS / "9_slides/template" / image)
        for ph in list(layout.placeholders):
            if ph.placeholder_format.idx not in (0, 1):
                ph._element.getparent().remove(ph._element)
    for ph in list(blank.placeholders):
        ph._element.getparent().remove(ph._element)

    title, info = cover.placeholders[0], cover.placeholders[1]
    place(title, 0.35, 3.4, 5.4, 1.15, MSO_ANCHOR.BOTTOM)
    list_style(title, [(32, None, 0, 0, 0, True, "1F2F7A")])
    place(info, 0.35, 4.75, 4.6, 1.3)
    list_style(info, [(18, None, 0, 0, 0, False, "000000")])

    title, body = content.placeholders[0], content.placeholders[1]
    place(title, 0.3, 0.22, 9.4, 0.85, MSO_ANCHOR.MIDDLE)
    list_style(title, [(32, None, 0, 0, 0, True, "1F2F7A")], align="ctr")
    place(body, LEFT_X, TOP, LEFT_W, BOTTOM - TOP + 0.25)
    list_style(body, [(22, "●", 0.28, 0.28, 16, False, "000000"),
                      (20, "–", 0.55, 0.25, 6, False, "000000"),
                      (18, "·", 0.78, 0.2, 3, False, "000000")])
    add_page_number(content)
    add_page_number(blank)
    return cover, content, blank


# ---------- 內容元件 ----------
def add_runs(paragraph, text: str, **font) -> None:
    """**重點** → 紅色粗體。"""
    for i, part in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
        if not part:
            continue
        run = paragraph.add_run()
        run.text = part
        if "size" in font:
            run.font.size = Pt(font["size"])
        if "color" in font:
            run.font.color.rgb = font["color"]
        if "bold" in font:
            run.font.bold = font["bold"]
        if i % 2:
            run.font.bold = True
            run.font.color.rgb = RED


def fill_lines(frame, lines, **font) -> None:
    """lines：(層級, 文字)。"""
    frame.clear()
    for i, (level, text) in enumerate(lines):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.level = level
        add_runs(p, text, **font)


def text_box(slide, x, y, w, h, lines, size=18, align=PP_ALIGN.LEFT, color=BLACK, bold=False,
             anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap, tf.vertical_anchor = True, anchor
    tf.margin_left = tf.margin_right = Inches(0.04)
    tf.margin_top = tf.margin_bottom = 0
    fill_lines(tf, [(0, t) for t in lines], size=size, color=color, bold=bold)
    for p in tf.paragraphs:
        p.alignment = align
    return box


def caption(slide, text, x=FIG_X, w=FIG_W, y=BOTTOM + 0.05):
    text_box(slide, x, y, w, 0.42, [text], size=12, align=PP_ALIGN.CENTER)


def picture(slide, path: Path, x, y, w, h):
    """等比放進 (x, y, w, h) 並置中；回傳實際位置。"""
    iw, ih = Image.open(path).size
    k = min(w / iw, h / ih)
    pw, ph = iw * k, ih * k
    px, py = x + (w - pw) / 2, y + (h - ph) / 2
    slide.shapes.add_picture(str(path), Inches(px), Inches(py), Inches(pw), Inches(ph))
    return px, py, pw, ph


def node(slide, x, y, w, h, lines, size=18, fill=LIGHT):
    s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.color.rgb = NAVY
    s.line.width = Pt(1.25)
    s.shadow.inherit = False
    tf = s.text_frame
    tf.word_wrap, tf.vertical_anchor = True, MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = 0
    fill_lines(tf, [(0, t) for t in lines], size=size, color=BLACK)
    for p in tf.paragraphs:
        p.alignment = PP_ALIGN.CENTER


def arrow(slide, x1, y1, x2, y2, color=NAVY):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(2)
    sub(c.line._get_or_add_ln(), "a:tailEnd", type="triangle", w="med", len="med")
    c.shadow.inherit = False


def table(slide, x, y, widths, rows, row_h=0.55, size=18):
    shape = slide.shapes.add_table(len(rows), len(widths), Inches(x), Inches(y), Inches(sum(widths)),
                                   Inches(row_h * len(rows)))
    t = shape.table
    for i, w in enumerate(widths):
        t.columns[i].width = Inches(w)
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            cell = t.cell(r, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if r == 0 else (LIGHT if r % 2 == 0 else WHITE)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            fill_lines(cell.text_frame, [(0, value)], size=size, color=WHITE if r == 0 else BLACK, bold=r == 0)


def bar_chart(slide, x, y, w, h, cats, series, fmt, colors, title=None, vmin=0, vmax=None, size=16):
    data = CategoryChartData()
    data.categories = cats
    for name, values in series:
        data.add_series(name, values)
    chart = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h),
                                   data).chart
    chart.font.size = Pt(size)
    chart.font.color.rgb = BLACK
    chart.has_title = title is not None
    if title:
        chart.chart_title.text_frame.text = title
        run = chart.chart_title.text_frame.paragraphs[0].runs[0]
        run.font.size, run.font.bold = Pt(size), True
    chart.has_legend = len(series) > 1
    if chart.has_legend:
        chart.legend.position, chart.legend.include_in_layout = XL_LEGEND_POSITION.TOP, False
    va = chart.value_axis
    va.visible, va.has_major_gridlines = False, False
    va.minimum_scale = vmin
    if vmax is not None:
        va.maximum_scale = vmax
    chart.category_axis.tick_label_position = -4134  # XL_TICK_LABEL_POSITION.LOW
    plot = chart.plots[0]
    plot.gap_width, plot.overlap = 60, 0
    for s, color in zip(plot.series, colors):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = color
        s.invert_if_negative = False
        s.data_labels.number_format, s.data_labels.number_format_is_linked = fmt, False
        s.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
        s.data_labels.show_value = True
        s.data_labels.font.size = Pt(size - 2)


def build() -> None:
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(10), Inches(6.25)
    cover, content, _ = build_master(prs)

    def page(title, bullets=None, note=""):
        s = prs.slides.add_slide(content)
        s.shapes.title.text = title
        body = s.placeholders[1]
        if bullets:
            fill_lines(body.text_frame, bullets)
        else:
            body._element.getparent().remove(body._element)
        s.notes_slide.notes_text_frame.text = note
        return s

    # 1 封面
    s = prs.slides.add_slide(cover)
    s.shapes.title.text = "單目視覺慣性里程計之\n室內建圖與自主導航系統"
    fill_lines(s.placeholders[1].text_frame,
               [(0, "專題報告"), (0, "報告人：（請補）"), (0, "指導老師：（請補）　日期：（請補）")])
    s.notes_slide.notes_text_frame.text = "大家好，我們的題目是只用一顆手機鏡頭加 IMU，讓小車建圖並自己導航。"

    # 2 自我介紹
    s = page("自我介紹", note="先簡單介紹自己和有興趣的方向。")
    node(s, 0.7, 1.55, 2.6, 3.3, ["大頭照", "（請補）"], fill=WHITE)
    text_box(s, 4.0, 1.55, 5.6, 0.45, ["Contact Information"], size=22, bold=True, color=NAVY)
    text_box(s, 4.0, 2.05, 5.6, 1.1, ["➢ 姓名：（請補）", "➢ 系所：（請補）", "➢ Email：（請補）"], size=20)
    text_box(s, 4.0, 3.5, 5.6, 0.45, ["Research Interests"], size=22, bold=True, color=NAVY)
    text_box(s, 4.0, 4.0, 5.6, 1.1, ["➢ （請補）", "➢ （請補）"], size=20)

    # 3 Motivation
    s = page("Motivation：為什麼做", [
        (0, "室內小車要能**自己走**"), (1, "建地圖、認位置"), (1, "開到指定的點"),
        (0, "感測器只有**手機鏡頭**和 IMU"), (1, "沒有雷射"), (1, "沒有輪速編碼器")],
        "沒有雷射和編碼器，位置和距離都要靠畫面估計。")
    picture(s, ASSETS / "1_real/real_1214_iphone14_boxes_tag.jpg", FIG_X, TOP, FIG_W, BOTTOM - TOP)
    caption(s, "車上 iPhone 14 Plus 實際看到的畫面（本專題錄影，2026-12-14）")

    # 4 相關研究
    s = page("相關研究比較", note="和我們最接近的三篇：同樣用單目加 IMU 建 2D 地圖、同樣用深度模型建圖、同樣把手機裝在車上。")
    table(s, 0.3, 1.2, [2.25, 1.55, 2.2, 1.95, 1.45], [
        ["研究", "載具", "定位", "地圖", "實機導航"],
        ["Ren et al., JFR 2025", "地面機器人", "VINS-Mono（單目＋IMU）", "特徵點→2D 格地圖", "模擬"],
        ["MonoNav, ISER 2023", "37 g 無人機", "光流里程計", "深度模型→3D", "有，15 趟"],
        ["Piggyback, arXiv 2025", "掃地機器人", "手機 IMU＋神經網路", "物品位置", "無"],
        ["**本專題**", "差速小車", "OpenVINS（手機＋MPU6050）", "深度模型→2D 格地圖", "**有**（Nav2）"]],
        row_h=0.7)
    caption(s, "依各論文內文整理；載具、場地、感測器都不同，不比數字", x=0.3, w=9.4, y=5.3)

    # 5 差異
    s = page("和相關研究的差異", [
        (0, "對 Ren 2025"), (1, "同樣 VIO→2D 地圖"), (1, "我們用**深度模型**補障礙"),
        (0, "對 MonoNav"), (1, "我們用 VIO 定位"),
        (0, "對 Piggyback"), (1, "我們讓車**自己導航**")],
        "Ren 只用特徵點，畫面上沒特徵的牆和障礙容易漏；我們每個像素都有估距離。")
    for name, x, label in (("ov_cam.png", FIG_X, "手機畫面"), ("ov_depth.png", FIG_X + 2.9, "本專題：每個像素的距離")):
        px, py, pw, ph = picture(s, FIGS / name, x, 1.6, 2.7, 2.2)
        text_box(s, px, py + ph + 0.05, pw, 0.3, [label], size=14, align=PP_ALIGN.CENTER)
    text_box(s, FIG_X, 4.3, FIG_W, 0.8, ["載具、場地都不同，", "只比做法，不比數字"], size=18, align=PP_ALIGN.CENTER)
    caption(s, "本專題實車錄影（2026-12-16）；Ren 2025 的地圖來自 VINS-Mono 的稀疏特徵點")

    # 4 Approach
    s = page("Approach：怎麼做", [
        (0, "手機傳畫面，**電腦運算**"),
        (0, "定位：**VIO**"), (1, "畫面＋IMU 推算位置"),
        (0, "深度：模型估距離"), (1, "畫成障礙地圖"),
        (0, "導航：規劃後控制馬達")],
        "整條流程是感測、定位、建圖、導航、控制，另外有安全監控擋在指令前面。")
    steps = ["感測：手機相機＋IMU", "定位：OpenVINS（VIO）", "建圖：DA3 單目深度",
             "導航：Nav2 規劃路線", "控制：ESP32 驅動馬達"]
    for i, t in enumerate(steps):
        y = TOP + i * 0.82
        node(s, 4.3, y, 3.6, 0.56, [t])
        if i:
            arrow(s, 6.1, y - 0.26, 6.1, y)
    node(s, 8.35, TOP + 1.3, 1.35, 1.8, ["安全監控", "異常就", "停車"], fill=WHITE)
    arrow(s, 7.9, TOP + 0.82 + 0.28, 8.35, TOP + 1.65, color=RED)
    arrow(s, 8.35, TOP + 2.8, 7.9, TOP + 4 * 0.82 + 0.28, color=RED)
    caption(s, "系統流程（本專題程式架構）")

    # 7 操作流程圖
    s = page("操作流程", [
        (0, "先建圖"), (1, "繞房間一圈"), (1, "**迴環修正**漂移"),
        (0, "再導航"), (1, "先**開機定位**"), (1, "在地圖上點目標"),
        (0, "全部在網頁上操作")],
        "建一次地圖之後就可以重複使用，每次開機要先認出自己在地圖哪裡。")
    text_box(s, 4.3, 1.25, 2.3, 0.3, ["建新地圖"], size=18, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    text_box(s, 7.25, 1.25, 2.3, 0.3, ["使用地圖"], size=18, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    for i, t in enumerate(("繞房間一圈", "迴環修正", "存成地圖包")):
        node(s, 4.3, 1.65 + i * 0.95, 2.3, 0.6, [t])
        if i:
            arrow(s, 5.45, 1.65 + i * 0.95 - 0.35, 5.45, 1.65 + i * 0.95)
    node(s, 7.25, 1.65, 2.3, 0.6, ["載入地圖"])
    node(s, 7.25, 2.6, 2.3, 0.6, ["開機定位"])
    d = s.shapes.add_shape(MSO_SHAPE.DIAMOND, Inches(7.25), Inches(3.45), Inches(2.3), Inches(0.85))
    d.fill.solid(); d.fill.fore_color.rgb = WHITE; d.line.color.rgb = NAVY; d.line.width = Pt(1.25); d.shadow.inherit = False
    d.text_frame.margin_left = d.text_frame.margin_right = 0
    fill_lines(d.text_frame, [(0, "認出位置？")], size=18, color=BLACK)
    d.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    node(s, 7.25, 4.6, 2.3, 0.6, ["點目標導航"])
    arrow(s, 6.6, 3.55, 7.25, 1.95)
    arrow(s, 8.4, 2.25, 8.4, 2.6)
    arrow(s, 8.1, 3.2, 8.1, 3.45)
    arrow(s, 9.0, 3.6, 9.0, 3.2, color=RED)
    text_box(s, 9.1, 3.25, 0.6, 0.3, ["否"], size=18, color=RED)
    arrow(s, 8.4, 4.3, 8.4, 4.6)
    text_box(s, 8.45, 4.27, 0.5, 0.3, ["是"], size=18)
    caption(s, "本專題網頁操作流程（hw/launcher.py）")

    # 5 Results and Impacts
    s = page("Results and Impacts：成果與影響", [
        (0, "沒雷射也能**建圖、導航**"),
        (0, "模擬：目標**全部到達**"),
        (0, "實車：能動，**還不穩定**"), (1, "定位仍會失效")],
        "模擬結果穩定，實車做得到但次數少、定位仍會失效。")
    table(s, FIG_X, 1.55, [2.0, 3.6], [
        ["項目", "結果"],
        ["模擬導航", "**28 / 28** 到達、0 碰撞"],
        ["實車導航", "4 個目標到達 **3**"],
        ["實車建圖", "自動沿牆繞行後自己停"],
        ["迴環修正", "誤畫障礙 21.7% → 5.4%"]], row_h=0.66)
    caption(s, "本專題實測；實車結果多為單次")

    # 6 系統總覽
    s = page("系統總覽：實車的同一瞬間", [
        (0, "① 車上手機畫面"),
        (0, "② 模型估出的**深度**"), (1, "紅近、藍紫遠"),
        (0, "③ 事先建好的地圖"), (1, "綠虛線：規劃路線"), (1, "橘點：車子位置")],
        "這三張是實車導航時同一時刻的資料。")
    for name, x, y, w, h, label in (("ov_cam.png", 4.15, 1.28, 2.4, 1.75, "① 畫面"),
                                    ("ov_depth.png", 4.15, 3.33, 2.4, 1.75, "② 深度"),
                                    ("ov_map.png", 6.7, 1.3, 3.05, 3.95, "③ 地圖與路線")):
        px, py, pw, ph = picture(s, FIGS / name, x, y, w, h)
        text_box(s, px, py + ph + 0.02, pw, 0.25, [label], size=14, align=PP_ALIGN.CENTER)
    caption(s, "本專題實車錄影（2026-12-16）", x=6.7, w=3.05)

    # 7 模擬
    s = page("先在模擬環境開發", [
        (0, "Gazebo 場景有**真值**"), (1, "只拿來評分"), (1, "不給導航使用"),
        (0, "7 輪導航 **28 / 28** 到達"),
        (0, "23 個停在 **20 cm** 內"),
        (0, "0 次碰撞")],
        "模擬裡有標準答案，方便先把流程做對，再搬到實車。")
    picture(s, ASSETS / "6_more/sim_gazebo_seed42_oblique.png", FIG_X, TOP, FIG_W, BOTTOM - TOP)
    caption(s, "本專題模擬（紀錄 115）；導航用模擬深度相機，不是單目估測")

    # 8 定位
    s = page("定位：用畫面＋IMU 推算位置", [
        (0, "比較兩套開源方法"),
        (0, "**OpenVINS** 成功次數多"), (1, "平均誤差相近"), (2, "0.244 m 對 0.243 m"),
        (0, "可用位姿比例"), (1, "**1.00** 對 0.49")],
        "兩者誤差差不多，但 OpenVINS 成功次數多、全程都有位置可用，所以選它。")
    bar_chart(s, 4.4, TOP, 5.1, 3.9, ["OpenVINS", "ORB-SLAM3"], [("成功次數", (8, 6))], "0", [BLUE],
              title="9 次測試的成功次數", vmax=9.6, size=18)
    caption(s, "本專題模擬實測，9 次（更新紀錄 006）")

    # 10 深度模型 模擬
    s = page("深度模型：老師與學生 (1/2)", [
        (0, "單張估**每點距離**"),
        (0, "大模型教小模型"),
        (0, "模擬誤差 AbsRel"), (1, "學生 **0.089**"), (1, "老師 0.095"),
        (0, "每張耗時"), (1, "15–21 ms 對 50 ms")],
        "模擬裡學生模型比老師快，平均誤差也略低。")
    tw, th = 1.36, 1.02
    for c, label in enumerate(("原圖", "真值", "老師 DA3", "學生")):
        text_box(s, FIG_X + c * 1.41, TOP, tw, 0.28, [label], size=14, align=PP_ALIGN.CENTER)
        for r in range(3):
            picture(s, FIGS / f"cmp_{r}{c}.png", FIG_X + c * 1.41, TOP + 0.32 + r * (th + 0.1), tw, th)
    text_box(s, FIG_X, TOP + 3.68, FIG_W, 0.25, ["深度顏色：紅近、藍紫遠"], size=12, align=PP_ALIGN.CENTER)
    caption(s, "本專題模擬（seed 42）固定位置三張；平均值取 1131 張")

    # 11 深度模型 實車
    s = page("深度模型：老師與學生 (2/2)", [
        (0, "實車近處學生**估太遠**"), (1, "0.75 m 內 **+79%**"), (1, "老師 +14%"),
        (0, "實車改用**老師 DA3**"),
        (0, "限制"), (1, "只量一段錄影"), (1, "只有一個房間")],
        "到實車就反過來了，學生近處差很多，所以實車用老師。")
    bar_chart(s, 4.05, TOP, 5.8, 3.95, ["<0.75", "0.75–1.25", "1.25–2", "2–3", "3–6"],
              [("老師 DA3", (0.14, 0.15, 0.10, -0.07, -0.10)), ("學生", (0.79, 0.41, 0.09, -0.11, -0.24))],
              '+0%;-0%;0%', [BLUE, ORANGE], vmin=-0.4, vmax=0.95, size=16)
    caption(s, "距離（m）對誤差，正值＝估太遠；2026-12-08 貼紙量距（紀錄 089）")

    # 12 迴環
    s = page("迴環修正讓地圖一致", [
        (0, "走越久，位置**漂移**越多"),
        (0, "認出走過的地方"), (1, "回頭修正整張圖"),
        (0, "軌跡被畫成障礙"), (1, "**21.7% → 5.4%**")],
        "車子開過的地方不該是障礙，這個比例下降代表前後兩圈對齊了。")
    picture(s, ASSETS / "2_mapping/real_1202_map_before_vs_after.png", FIG_X, TOP, FIG_W, BOTTOM - TOP)
    caption(s, "修正前（左）與後（右）；2026-12-02 實車錄影離線重跑（紀錄 081）")

    # 13 看畫面自動駕駛
    s = page("看畫面決定方向", [
        (0, "模仿人開車"), (1, "選**左、直、右**"), (1, "ResNet18"),
        (0, "同一房間 **0.799**"),
        (0, "換一天降到 **0.491**"), (1, "亂猜是 0.33"),
        (0, "另加**深度防撞**")],
        "模型換一天的畫面成績掉很多，所以不能只靠它，還要深度防撞。")
    bar_chart(s, 4.4, TOP, 5.1, 3.9, ["同一房間", "換一天"], [("平衡準確率", (0.799, 0.491))], "0.000", [BLUE],
              title="單張畫面的平衡準確率", vmax=1.0, size=18)
    caption(s, "本專題實車資料，模型 bc_v2（紀錄 073、083）")

    # 14 安全監控
    s = page("安全監控：定位異常就停車", [
        (0, "所有指令**先經過它**"),
        (0, "定位中斷或車速異常"), (1, "停車、**重啟定位**"),
        (0, "只是資料晚到"), (1, "停車等待"),
        (0, "車子卡住"), (1, "停幾秒")],
        "定位壞掉時最危險，所以由一個獨立節點決定要停、要等還是重啟。")
    node(s, 4.3, 1.45, 1.9, 0.9, ["正常"])
    node(s, 7.8, 1.45, 1.9, 0.9, ["恢復中"], fill=WHITE)
    arrow(s, 6.2, 1.72, 7.8, 1.72, color=RED)
    arrow(s, 7.8, 2.1, 6.2, 2.1)
    text_box(s, 6.2, 1.33, 1.6, 0.3, ["定位異常"], size=18, align=PP_ALIGN.CENTER)
    text_box(s, 6.2, 2.18, 1.6, 0.3, ["認回位置"], size=18, align=PP_ALIGN.CENTER)
    node(s, 4.3, 4.1, 1.9, 0.9, ["等資料"])
    node(s, 7.0, 4.1, 1.9, 0.9, ["卡住"])
    arrow(s, 4.75, 2.35, 4.75, 4.1)
    arrow(s, 5.15, 4.1, 5.15, 2.35)
    arrow(s, 5.9, 2.35, 7.4, 4.1)
    arrow(s, 7.9, 4.1, 6.2, 2.3)
    text_box(s, 3.95, 3.05, 0.75, 0.6, ["資料", "停住"], size=18, align=PP_ALIGN.RIGHT)
    text_box(s, 5.25, 3.05, 0.8, 0.6, ["資料", "回來"], size=18)
    text_box(s, 5.85, 3.65, 1.1, 0.3, ["車沒動"], size=18)
    text_box(s, 7.45, 2.95, 1.2, 0.3, ["時間到"], size=18)
    caption(s, "安全監控節點 vio_guard 的狀態圖（依本專題程式）")

    # 15 自動建圖
    s = page("實車自動建圖：沿左牆繞行", [
        (0, "和左側保持約 0.35 m"),
        (0, "**135 s** 走 20.5 m"), (1, "回起點附近自己停"),
        (0, "停車處離起點 **0.49 m**"),
        (0, "兩種走法各只測 **1 次**"), (1, "不能判定優劣")],
        "車子能自己沿牆繞一圈並停下來，但兩種走法還沒有足夠次數可以比較。")
    picture(s, ASSETS / "2_mapping/1217_沿左牆路線.png", 4.15, TOP, 2.7, BOTTOM - TOP)
    bar_chart(s, 6.9, TOP, 2.95, 3.9, ["沿左牆", "往未知偏"], [("面積", (28.1, 52.6))], "0.0", [BLUE],
              title="看過面積（m²）", vmax=60, size=14)
    caption(s, "2026-12-17 實車；系統估計值，兩次起點與時間不同（紀錄 164–168）")

    # 16 自主導航
    s = page("實車自主導航", [
        (0, "4 個目標**到達 3**"),
        (0, "回出發點"), (1, "系統估差 0.06 m"), (1, "實量差 **0.15 m**"), (1, "車頭偏約 **90°**"),
        (0, "系統自估**不能當精度**")],
        "系統覺得自己很準，實際量起來有落差，這是目前要誠實交代的地方。")
    picture(s, FIGS / "nav_map.png", FIG_X, TOP, FIG_W, 3.55)
    for i, (color, label) in enumerate(((BLUE, "目標 1"), (RGBColor(0x2E, 0x7D, 0x32), "目標 2"),
                                         (RGBColor(0xEF, 0x6C, 0x00), "回出發點"),
                                         (RGBColor(0xC6, 0x28, 0x28), "目標 3（中止）"))):
        x = (4.2, 5.45, 6.7, 8.1)[i]
        arrow_line = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x), Inches(5.02),
                                            Inches(x + 0.25), Inches(5.02))
        arrow_line.line.color.rgb, arrow_line.line.width = color, Pt(4)
        text_box(s, x + 0.28, 4.91, 1.55 if i == 3 else 0.95, 0.25, [label], size=12)
    caption(s, "系統估計的軌跡，2026-12-16（紀錄 128）")

    # 17 問題
    s = page("遇到的問題", [
        (0, "定位車速**突然異常**"), (1, "判定失效、停車"), (1, "原因未完全確定"),
        (0, "相機斷線"), (1, "位置飄到 **107 m**"),
        (0, "開機定位時間不穩")],
        "目前最主要的不穩定來源是定位。")
    picture(s, FIGS / "fail_abort.png", FIG_X, TOP, FIG_W, 2.0)
    picture(s, FIGS / "fail_lost.png", FIG_X, TOP + 2.02, FIG_W, 2.0)
    caption(s, "本專題實車紀錄，2026-12-16（紀錄 128、144、145）")

    # 18 方向與能力
    s = page("想做的方向與需要的能力", [
        (0, "下一步"), (1, "同場地**多次重測**"), (1, "捲尺實量誤差"), (1, "查定位異常原因"),
        (0, "需要的背景能力"), (1, "ROS 2、電腦視覺"), (1, "深度學習、嵌入式")],
        "接下來先把次數做夠、量出真實誤差，謝謝大家，歡迎提問。")
    picture(s, ASSETS / "6_more/real_1214_replay_rviz.png", FIG_X, TOP, FIG_W, BOTTOM - TOP)
    caption(s, "實車錄影重播的地圖與路線（2026-12-14，本專題）")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    check(prs)
    print(OUT)


def check(prs) -> None:
    """頁數、超出投影片、內文小於 18 pt（圖說 12–14 除外）、圖片解析度。"""
    print("頁數", len(prs.slides))
    for n, s in enumerate(prs.slides, 1):
        for sh in s.shapes:
            if sh.left < 0 or sh.top < 0 or sh.left + sh.width > prs.slide_width or sh.top + sh.height > prs.slide_height:
                print(n, "超出版面", sh.name)
            if sh.shape_type == 13:
                dpi = sh.image.size[0] / (sh.width / 914400)
                if dpi < 110:
                    print(n, "圖片解析度偏低", round(dpi))
            if sh.has_text_frame:
                small = {r.font.size.pt for p in sh.text_frame.paragraphs for r in p.runs
                         if r.font.size and r.font.size.pt < 18}
                if small:
                    print(n, "小字（應只有圖說）", sorted(small), sh.text_frame.text[:30])


if __name__ == "__main__":
    build()
