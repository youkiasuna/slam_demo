"""從 docs/updates 的檔名（日期＋標題）統計每週各工作項目的更新紀錄數，輸出 gantt.json 給 build_report.js。

分類只看標題關鍵字，一筆紀錄可能同時算入多個項目；沒有對到任何關鍵字的紀錄不列入。
用法：python3 report_assets/11_report/make_gantt.py
"""
import datetime as dt
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = pathlib.Path(__file__).with_name('gantt.json')

START = dt.date(2026, 10, 19)  # 第一筆紀錄 10-23 所在週的週一
WEEKS = 9

ITEMS = [
    ('環境建置與模擬資料收集', r'初始化|開發計劃|資料收集|第一份錄影'),
    ('定位方法比較（OpenVINS／ORB-SLAM3、單雙目、編碼器）', r'SLAM|OpenVINS|雙目|編碼器|特殊場景|劣化|直方圖|研究依據|時間差估計|尺度塌縮|純相機'),
    ('單目深度與知識蒸餾', r'深度|DA3|蒸餾|學生模型|測距'),
    ('建圖與迴環修正', r'建圖|迴環|位姿圖|凍結地圖|鎖住|FREEZE|掃描|補死角|補掃|重建地圖|地圖以鏡頭|地圖包|即時更新|實際場地|點雲|覆蓋面積|地圖準度'),
    ('導航與安全監控（Nav2、vio_guard）', r'導航|避障|Nav2|碰撞|卡住|倒退|倒車|MPPI|costmap|VIO失效|VIO中斷|停車|恢復|激勵|推不動|加力|擦撞|探索|原地轉'),
    ('開機定位（重新定位、錨點）', r'重新定位|錨點|錨定|認位置|開機定位|關鍵影格|繞圈半徑|自轉|朝向漂移|朝向誤|單張錨點|開機自動定位|盲掃|關鍵幀'),
    ('實車硬體、串流與校正', r'實車|實機|手機|ESP32|IMU|校正|iPhone|馬達|車速|地板|EKF|串流|鏡頭'),
    ('行為模仿與自動駕駛', r'行為模仿|自動駕駛|看畫面|沿左牆|沿牆|未掃描|自動行駛'),
    ('操作介面（遙控網頁、啟動頁）', r'網頁|啟動頁|互動模式|儀表板|手機頁|嵌入|一鍵|互動'),
    ('報告與簡報', r'報告|簡報|講稿|圖表|素材|論文|模型比較|流程圖|架構圖|總覽圖|案例圖|軌跡圖|資料流圖|並排圖|指引|大綱|解析圖'),
]


def main():
    files = sorted((ROOT / 'docs' / 'updates').glob('2026-*.md'))
    counts = {name: [0] * WEEKS for name, _ in ITEMS}
    unmatched = []
    for f in files:
        m = re.match(r'(\d{4}-\d{2}-\d{2})_\d+_(.+)\.md$', f.name)
        if not m:
            continue
        day = dt.date.fromisoformat(m.group(1))
        week = (day - START).days // 7
        title = m.group(2)
        hit = False
        for name, pat in ITEMS:
            if re.search(pat, title):
                counts[name][week] += 1
                hit = True
        if not hit:
            unmatched.append(f.name)
    weeks = [(START + dt.timedelta(days=7 * i)).strftime('%m/%d') for i in range(WEEKS)]
    out = {
        'weeks': weeks,
        'rows': [{'name': name, 'counts': counts[name]} for name, _ in ITEMS],
        'n_records': len(files),
        'n_unmatched': len(unmatched),
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f'{len(files)} records, {len(unmatched)} unmatched')
    for name, _ in ITEMS:
        print(f'{name:30s}', counts[name])
    for u in unmatched:
        print('  unmatched:', u)


if __name__ == '__main__':
    main()
