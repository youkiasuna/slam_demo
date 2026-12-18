const fs = require('fs');
const path = require('path');
const sizeOf = (p) => { const { execSync } = require('child_process'); const o = execSync(`python3 -c "from PIL import Image;im=Image.open('${p}');print(im.size[0],im.size[1])"`).toString().trim().split(' '); return { w: +o[0], h: +o[1] }; };
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow, TableCell,
  WidthType, ShadingType, BorderStyle, ImageRun, PageBreak, LevelFormat, Footer, PageNumber,
  TableOfContents, Header,
} = require('docx');

const A = path.join(__dirname, '..') + '/';
const OUT = process.argv[2];
const FONT = { ascii: 'Arial', hAnsi: 'Arial', eastAsia: 'Microsoft JhengHei', cs: 'Arial' };
const CW = 9638; // content width DXA (A4, 2 cm margins)

// inline **bold** parser
function runs(text, opts = {}) {
  const parts = text.split(/(\*\*[^*]+\*\*)/);
  return parts.filter(s => s).map(s => s.startsWith('**')
    ? new TextRun({ text: s.slice(2, -2), bold: true, font: FONT, ...opts })
    : new TextRun({ text: s, font: FONT, ...opts }));
}
const P = (t, o = {}) => new Paragraph({ children: runs(t, o.run || {}), spacing: { after: 120, line: 340 }, alignment: o.align, ...(o.p || {}) });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: t, font: FONT })], pageBreakBefore: true });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: t, font: FONT })] });
const H3 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun({ text: t, font: FONT })] });
const B = (t, lvl = 0) => new Paragraph({ numbering: { reference: 'bul', level: lvl }, children: runs(t), spacing: { after: 60, line: 320 } });
const N = (t, ref = 'num') => new Paragraph({ numbering: { reference: ref, level: 0 }, children: runs(t), spacing: { after: 60, line: 320 } });
const TODO = (t) => new Paragraph({ children: [new TextRun({ text: t, font: FONT, color: 'C2553F', bold: true })], spacing: { after: 120 } });

const border = { style: BorderStyle.SINGLE, size: 4, color: 'BFC5CE' };
const borders = { top: border, bottom: border, left: border, right: border };
function T(headers, rows, widths) {
  const sum = widths.reduce((a, b) => a + b, 0);
  const w = widths.map(x => Math.round(x * CW / sum));
  w[w.length - 1] += CW - w.reduce((a, b) => a + b, 0);
  const cell = (txt, i, head) => new TableCell({
    width: { size: w[i], type: WidthType.DXA }, borders,
    shading: head ? { fill: 'E8EBEF', type: ShadingType.CLEAR, color: 'auto' } : undefined,
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: String(txt).split('\n').map(line => new Paragraph({ children: runs(line, { size: 20, bold: head || undefined }), spacing: { after: 0, line: 280 } })),
  });
  return new Table({
    width: { size: CW, type: WidthType.DXA }, columnWidths: w,
    rows: [new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, i, true)) }),
      ...rows.map(r => new TableRow({ children: r.map((c, i) => cell(c, i, false)) }))],
  });
}
let figN = 0, tabN = 0;
const TC = (t) => { tabN++; return new Paragraph({ children: [new TextRun({ text: `表 ${tabN}　${t}`, font: FONT, bold: true, size: 20 })], spacing: { before: 200, after: 80 }, keepNext: true }); };
const tabRef = () => `表 ${tabN + 1}`;
function F(file, cap, wpx = 600) {
  figN++;
  const p = A + file; const s = sizeOf(p);
  const h = Math.round(wpx * s.h / s.w);
  const type = p.endsWith('.jpg') ? 'jpg' : 'png';
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 160 }, children: [new ImageRun({ type, data: fs.readFileSync(p), transformation: { width: wpx, height: h }, altText: { title: cap, description: cap, name: path.basename(file) } })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 }, children: [new TextRun({ text: `圖 ${figN}　${cap}`, font: FONT, size: 20, color: '4A5568' })] }),
  ];
}
const SP = () => new Paragraph({ children: [], spacing: { after: 60 } });

const c = [];
// ---------- cover ----------
c.push(new Paragraph({ spacing: { before: 2400 }, alignment: AlignmentType.CENTER, children: [new TextRun({ text: '專題書面報告', font: FONT, size: 28, color: '4A5568' })] }));
c.push(new Paragraph({ spacing: { before: 400, after: 200 }, alignment: AlignmentType.CENTER, children: [new TextRun({ text: '單目視覺慣性里程計之室內建圖與自主導航系統', font: FONT, size: 44, bold: true })] }));
c.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 1600 }, children: [new TextRun({ text: 'Monocular Visual-Inertial Odometry for Indoor Mapping and Autonomous Navigation', font: FONT, size: 24, italics: true, color: '4A5568' })] }));
for (const [k, v] of [['報告人', '高翊峰、蘇峰玄、許育銘'], ['指導老師', '（請補）'], ['系所', '（請補）'], ['日期', '2026 年 12 月 18 日']]) {
  c.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 120 }, children: [new TextRun({ text: `${k}：`, font: FONT, size: 26, bold: true }), new TextRun({ text: v, font: FONT, size: 26, color: v.includes('請補') ? 'C2553F' : undefined })] }));
}
// ---------- abstract & toc ----------
c.push(new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: true, children: [new TextRun({ text: '摘要', font: FONT })] }));
c.push(P('本專題讓一台沒有光達、沒有深度相機、也沒有輪速編碼器的差速小車，只靠車上一支手機的單目相機與一顆 MPU6050 IMU，完成室內建圖、載入地圖後的開機定位，以及在地圖上指定目的地後的自主導航。系統以 ROS 2 Jazzy 整合：定位採用開源的 OpenVINS 視覺慣性里程計；障礙物距離由單目公尺深度模型 DA3 Metric Large 估計並投影成 2D 佔據格地圖；迴環偵測與重新定位使用自行實作的 ORB 特徵＋PnP 與位姿圖修正；路徑規劃與控制使用 Nav2。另以知識蒸餾訓練一個較快的學生深度模型，與 ResNet18 行為模仿模型組成「只看畫面自動駕駛」的模式。'));
c.push(P('每個環節都在相同資料上比較兩種以上做法後才選定。模擬中 OpenVINS 與 ORB-SLAM3 的軌跡誤差相近（ATE 0.244 m 對 0.243 m），但 OpenVINS 全程有位置輸出（可用比例 1.00 對 0.49）。實車上，迴環修正把車子走過卻被畫成障礙的格子比例由 21.7% 降到 5.4%；開機定位有效的 12 次中成功 7 次；有紀錄的 7 個導航目標到達 3 個，模擬 28 個目標全部到達。主要的不穩定來源是實車導航中 VIO 被判失效。報告最後對照原訂目標自評，並列出待補強之處。'));
c.push(P('**關鍵詞**：單目視覺慣性里程計、單目深度估計、知識蒸餾、佔據格地圖、迴環修正、Nav2'));
c.push(new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: true, children: [new TextRun({ text: '目錄', font: FONT })] }));
c.push(new TableOfContents('目錄', { hyperlink: true, headingStyleRange: '1-2' }));
c.push(P('（在 Word 中按右鍵「更新功能變數」即可產生目錄頁碼。）', { run: { color: '6B7585', size: 20 } }));

// ---------- 1 ----------
c.push(H1('第 1 章　緒論：問題定義'));
c.push(H2('1.1 應用情境與需求'));
c.push(P('室內移動機器人要自己到達指定地點，通常需要兩件事：一張環境地圖，以及隨時知道自己在地圖上的哪裡。常見做法是使用光達或深度相機，但這些感測器成本與重量都較高。本專題要回答的問題是：**只用一支手機的單目相機加上 IMU，小車能不能建出室內地圖，並自主導航到使用者指定的地點？**'));
c.push(P('預期的使用方式是：使用者先讓車子在室內繞一圈建出地圖並存檔；之後任何時候開機載入地圖，車子自己認出所在位置；使用者在網頁的地圖上點選目的地，車子規劃路線並開過去。'));
c.push(H2('1.2 系統輸入、輸出與兩項任務'));
c.push(TC('系統的輸入與輸出'));
c.push(T(['項目', '內容'], [
  ['輸入', '車上手機（iPhone 14 Plus）後鏡頭 640×480 影像，經網頁傳到電腦；車上 ESP32 讀取的 MPU6050 IMU（約 200 Hz）'],
  ['輸出', '2D 佔據格地圖（每格標記空地、障礙或未知）、車子在地圖上的位置與朝向、送給馬達的速度指令'],
  ['使用者操作', '遙控網頁：選擇建新地圖或載入舊地圖、搖桿遙控、在地圖上點選目標、停車'],
], [1, 5]));
c.push(P('系統包含兩項任務，且第二項依賴第一項的產出：'));
c.push(N('**建圖**：車子（由搖桿或自動駕駛）在室內繞行一圈，回到走過的地方時做迴環修正，產出地圖包（佔據格地圖與帶有特徵與位姿的關鍵幀）。'));
c.push(N('**指定目的地導航**：載入地圖包後先開機定位，接著使用者在地圖上點目標，由 Nav2 規劃路線並控制車子到達。'));
c.push(H2('1.3 專題範圍與假設'));
c.push(B('感測器只用手機單目相機與 MPU6050。輪速編碼器與雙目只在模擬中當對照組，不在實車採用（不增加硬體）。'));
c.push(B('場景為室內平地；地圖為 2D，不處理樓梯與多樓層。'));
c.push(B('模型推論、建圖與導航都在一台有 GPU（RTX 3090）的電腦上執行，手機與 ESP32 透過 WiFi 傳資料。'));
c.push(B('模擬（Gazebo）提供的真值只用於評分與資料收集時的駕駛，不進入定位或導航。'));
c.push(H2('1.4 成功判準'));
c.push(TC('各任務的判定方式'));
c.push(T(['任務', '判定方式', '限制'], [
  ['導航到達', 'Nav2 判定車子位置距目標 ≤ 0.1 m（xy_goal_tolerance），不要求朝向', '實車用的是系統自己估計的位置，沒有外部真值'],
  ['模擬導航精度', '以 Gazebo 真值計算停車位置距目標 ≤ 0.2 m', '只在模擬'],
  ['開機定位成功', '重新定位模組在地圖上錨定位置（通過多視角一致性與深度核對）', '實車沒有真值核對錨定是否正確'],
  ['建圖完成', '繞行一圈並完成迴環修正，產出地圖包', '地圖品質以「走過的格子被畫成障礙的比例」間接評估'],
], [1.2, 2.6, 2.2]));

// ---------- 2 ----------
c.push(H1('第 2 章　技術困難'));
c.push(P('單目相機加 IMU 的組合便宜且輕，但每一個環節都有對應的困難。'+tabRef()+'整理困難、它造成的問題與本專題的因應方式，每項都在第 4、5 章有對應的方法與實驗。'));
c.push(TC('技術困難與因應'));
c.push(T(['困難', '造成的問題', '本專題的因應', '實際觀察'], [
  ['單目看不出距離（尺度）', '只靠影像無法知道移動了幾公尺', '視覺慣性里程計（OpenVINS），由 IMU 加速度推出公尺尺度', '模擬弱激勵（近等速）時單目 3/3 發散（紀錄 058）'],
  ['單目沒有深度', '無法知道牆與障礙物在幾公尺外，無法建佔據格地圖', '單目公尺深度模型 DA3，逐像素估距離後投影', '實車 0.75 m 內高估約 14%（紀錄 089）'],
  ['誤差隨距離累積', '繞一圈回到起點時地圖對不起來，走過的路被畫成障礙', '外觀迴環偵測（ORB＋PnP）與位姿圖修正', '實車一圈後漂移 0.40 m（12-08 建圖）'],
  ['開機時不知道自己在哪', '載入舊地圖後無法導航', '以關鍵幀比對做重新定位，加多視角與深度核對防止認錯', '實車耗時 55–459 s，不穩定'],
  ['即時運算資源', '深度模型每張 50 ms，自動駕駛需要更快的反應', '知識蒸餾出學生模型（15–21 ms）', '學生模型近處誤差較大（紀錄 089）'],
  ['實車與模擬落差', '模擬選出的方法在實車可能不成立', '用貼紙量距在實車重新比較深度模型', '模擬較好的學生模型在實車近處較差'],
], [1.3, 1.6, 1.9, 1.6]));

// ---------- 3 ----------
c.push(H1('第 3 章　文獻回顧'));
c.push(H2('3.1 相近研究的比較'));
c.push(P('與本專題題目最接近的研究整理於'+tabRef()+'。比較的重點是「各自如何處理單目定位、地圖與導航」，由於載具、場地與評估方式都不同，不比較數字。'));
c.push(TC('相近研究比較'));
c.push(T(['研究', '載具', '定位', '地圖', '實機導航', '與本專題的關係'], [
  ['Ren et al., JFR 2025 [13]', '地面機器人', 'VINS-Mono（單目＋IMU）', '特徵點 → 2D 佔據格', '只在模擬', '題目最接近；地圖只用稀疏特徵點'],
  ['MonoNav, ISER 2023 [14]', '37 g 無人機', '光流里程計', '深度模型 → 3D', '有，15 趟', '同樣用單目深度建圖，定位方式不同'],
  ['Piggyback, arXiv 2025 [15]', '掃地機器人', '手機 IMU＋神經網路', '物品位置', '無', '同樣把手機裝在機器人上'],
  ['本專題', '小車＋手機', 'OpenVINS（單目＋IMU）', 'DA3 深度 → 2D 佔據格', '有', '—'],
], [1.5, 1, 1.4, 1.4, 0.8, 1.8]));
c.push(P('研究內容依各論文本文整理（report_assets/同類論文圖表對照.md）。'));
c.push(H2('3.2 各環節的既有方法'));
c.push(H3('視覺慣性定位：濾波法與最佳化法'));
c.push(P('濾波法以 OpenVINS [10] 為代表，採 MSCKF 架構，每張影像更新一次狀態、不回頭修改過去，計算量固定。最佳化法以 ORB-SLAM3 [11] 為代表，選出關鍵幀反覆最佳化，並內建迴環與多地圖，但需要先完成初始化才輸出位姿。兩者都是開源且被廣泛使用的系統。'));
c.push(H3('單目深度估計與知識蒸餾'));
c.push(P('Depth Anything V2 [2] 輸出相對深度，需要另外對齊尺度；Depth Anything 3 [1] 的 Metric 版本直接輸出公尺深度。知識蒸餾 [4] 讓小模型學習大模型的輸出以換取速度；本專題的損失採用尺度不變對數誤差（SILog）[3]。'));
c.push(H3('特徵比對與重新定位'));
c.push(P('ORB [7] 是人工設計的二進位特徵，速度快；DISK [8] 與 LightGlue [9] 分別是學習式的特徵點與配對器。找到對應點後，以 PnP 求出相機在地圖上的位姿。'));
c.push(H3('導航'));
c.push(P('Nav2 [12] 是 ROS 2 的標準導航框架，提供全域規劃、路徑跟隨與代價地圖。'));
c.push(H2('3.3 使用的開源程式、模型與授權'));
c.push(P(tabRef()+'列出本專題直接使用、修改或作為起點的開源程式與預訓練模型。版本取自 third_party 目錄的 git commit 與 pixi.lock，授權取自各專案 LICENSE 檔或模型頁；標「未查」者尚未核對。'));
c.push(TC('開源程式與模型'));
c.push(T(['名稱', '作者／維護者', '網址', '版本', '授權', '本專題的用法'], [
  ['OpenVINS', 'RPNG, University of Delaware', 'github.com/rpng/open_vins', 'commit 6948812（2025-11-30）', 'GPL-3.0', '修改：6 個補丁（ROS 2 Jazzy 移植、靜止與旋轉提示、零速輸出、偏差先驗、輪速輸入）'],
  ['ORB-SLAM3', 'UZ-SLAMLab, Universidad de Zaragoza', 'github.com/UZ-SLAMLab/ORB_SLAM3', 'commit 4452a3c（2022-02-10）', 'GPL-3.0', '對照組，加 1 個補丁'],
  ['Nav2', 'Open Navigation', 'ROS 2 Jazzy 套件 ros-jazzy-nav2-bringup', '1.3.13', '未查', '直接使用，參數自調（nav/config/nav2_params.yaml）'],
  ['DA3 Metric Large', 'ByteDance Seed（Depth Anything 3）', 'Hugging Face depth-anything/DA3METRIC-LARGE', '預訓練權重', 'Apache-2.0', '直接推論（教師模型、實車地圖）；推論包裝自寫'],
  ['Depth Anything V2 Small', 'Depth Anything 團隊', 'Hugging Face depth-anything/Depth-Anything-V2-Small-hf', '預訓練權重', 'Apache-2.0', '學生模型的起點，自行蒸餾訓練'],
  ['Depth Anything V2 Base / Large', '同上', '同上', '預訓練權重', 'CC-BY-NC-4.0', '只用於比較與檢查'],
  ['ResNet18', 'torchvision', 'pytorch.org/vision', 'ImageNet 權重', '未查', '行為模仿的起點，自行訓練'],
  ['kornia（DISK、LightGlue）', 'kornia 團隊', 'github.com/kornia/kornia', '0.8.2', '未查', '只做比較，沒有採用'],
  ['OpenCV', 'OpenCV 團隊', 'opencv.org', '4.x', '未查', 'ORB 特徵、PnP（cv2.solvePnPRansac）'],
], [1.2, 1.3, 1.6, 1.1, 0.8, 2]));
c.push(P('**自行開發的部分**：重新定位與迴環偵測（nav/relocalizer.py）、位姿圖最佳化（nav/posegraph.py）、即時深度節點與佔據格建圖（depth/live_depth_node.py、nav/live_mapper.py）、VIO 安全監控（nav/vio_guard.py）、自動駕駛與自動探索（drive/）、手機串流（phone/）與遙控網頁（hw/teleop_web.py）、ESP32 韌體（firmware/esp32_car）、深度蒸餾與行為模仿的訓練程式（depth/distill/train.py、drive/train_policy.py）、模擬場景與評估工具（sim/、tools/）。'));
c.push(H2('3.4 小結'));
c.push(P('既有研究已證明「單目＋IMU 建 2D 地圖」與「單目深度建圖導航」各自可行，但 Ren 等人的地圖只用稀疏特徵點、導航只在模擬，MonoNav 的定位不是視覺慣性。開源的 OpenVINS、DA3 與 Nav2 提供了定位、深度與導航的基礎，但它們之間的整合、迴環修正、開機定位與安全監控沒有現成方案。因此本專題的技術路線是：**以 OpenVINS 定位、DA3 逐像素深度補足牆面與障礙物、自行實作迴環與重新定位，並在實車上走完整條流程**；每個環節都先在相同資料上比較替代方案再選定。'));

// ---------- 4 ----------
c.push(H1('第 4 章　本專題採用的方法'));
c.push(H2('4.1 方法選擇與設計理由'));
c.push(P(tabRef()+'整理每個環節比較過的方案與選擇理由。各列的測試資料不同，數字只能在同一列內比較；詳細結果見第 5 章。'));
c.push(TC('各環節的選擇與依據'));
c.push(T(['環節', '採用', '對照', '依據（同一份資料）', '選擇理由'], [
  ['定位', 'OpenVINS', 'ORB-SLAM3', '模擬 9 次：ATE 0.244 對 0.243 m；成功 8/9 對 6/9；可用比例 1.00 對 0.49（紀錄 006）', '精度相近，但導航每一刻都需要位置'],
  ['深度模型', 'DA3 Metric Large（地圖）', 'DA-V2 Small / Large', '模擬 AbsRel 0.153 對 0.249 / 0.248（紀錄 008）', 'DA3 直接輸出公尺且誤差最小'],
  ['深度分工', '地圖用教師模型；自動駕駛安全層用學生模型', '全部用學生模型', '實車 0.75 m 內：教師 +14%、學生 +79%；延遲 50 對 15–21 ms（紀錄 016、089）', '地圖要準、安全層要快'],
  ['深度尺度', '不校正', '地板校正', '實車 2–6 m 地板校正後高估 +145%～+167%（紀錄 089）', '校正讓遠處變差'],
  ['特徵比對', 'ORB＋PnP', 'DISK＋LightGlue', '模擬 200 組：成功 99% 對 100%；誤差 2.9 對 4.2 mm；28 對 59 ms（紀錄 010）', '成功率相近、ORB 快一倍'],
  ['行為模仿', 'bc_v2', 'bc_v3、bc_v4', '換一天的畫面平衡準確率 bc_v2 0.491、bc_v3 0.530（紀錄 083）', '新版提升有限且未實車行駛'],
], [0.9, 1.3, 1.1, 2.4, 1.3]));
c.push(H2('4.2 系統架構'));
c.push(P('圖 1 是實車系統的組成與資料流。車上硬體只有手機與 ESP32；其餘模組都在電腦上以 ROS 2 節點執行。手機影像同時送往深度節點與 OpenVINS；OpenVINS 結合 IMU（與地板視覺里程估計的車速）輸出位置；重新定位模組提供迴環修正量與開機錨點；建圖節點以深度與位置更新佔據格地圖；Nav2 在地圖上規劃並輸出速度指令。所有速度指令（遙控、Nav2、自動駕駛）都要經過 vio_guard，定位異常時由它停車。'));
c.push(...F('7_diagrams/system_dataflow.png', '實車系統架構與資料流（橘：車上硬體；藍：定位；綠：建圖與導航；紅線：控制指令；虛線：監控）'));
c.push(...F('7_diagrams/system_overview_real.png', '實車導航同一時刻的系統畫面：手機影像、DA3 深度、地圖與路線、IMU 轉速與馬達指令', 560));
c.push(H2('4.3 操作流程'));
c.push(P('圖 3 是使用者的操作流程，從網頁啟動頁開始，依是否建新地圖分成兩條路，最後都進入導航。任何階段若 VIO 異常或感測資料停住，車子先停車等待；判定 VIO 失效則重新定位。圖 4 則列出每個階段啟用的模組。'));
c.push(...F('7_diagrams/system_workflow.png', '操作流程（網頁啟動）', 430));
c.push(...F('10_process/C_模式運作矩陣.png', '各運作模式啟用的模組（深藍：運作；淺藍：部分運作；灰：不運作）'));
c.push(H2('4.4 核心模組'));
const mod = (name, rows, extra = []) => { c.push(H3(name)); c.push(T(['項目', '說明'], rows, [1, 5])); extra.forEach(e => c.push(e)); c.push(SP()); };
mod('(1) 視覺慣性定位：OpenVINS', [
  ['輸入', '手機影像（640×480）、MPU6050 IMU、地板視覺里程估計的車速'],
  ['處理', 'MSCKF 濾波：追蹤影像特徵點，與 IMU 積分一起估計位置、速度、朝向與 IMU 偏差；本專題補丁加入靜止與原地轉提示、零速輸出等'],
  ['輸出', '車子位姿（TF：odom → base_link）'],
  ['角色', '回答「我在哪」，是建圖、迴環與導航的基礎'],
]);
mod('(2) 單目深度與佔據格建圖：DA3＋live_mapper', [
  ['輸入', '手機影像、相機內參、OpenVINS 位姿'],
  ['處理', 'DA3 Metric Large 輸出標準焦距 300 px 下的深度，乘以 mean(fx, fy)/300 換成公尺；依位姿把每個像素投影到地面平面，更新 2D 佔據格（記錄空地、障礙、未知）'],
  ['輸出', '佔據格地圖（/map）、前方障礙點雲（給 Nav2 的區域代價地圖）'],
  ['角色', '回答「前面東西多遠」，產生導航用的地圖'],
]);
mod('(3) 知識蒸餾：學生深度模型', [
  ['教師／學生角色', '教師：DA3 Metric Large（大、準、每張約 50 ms）。學生：Depth-Anything-V2-Small（24.8 M 參數，輸入 392×294）'],
  ['訓練資料', '教師模型標註的錄影共 17764 張，其中模擬 16325 張、實車 1439 張（紀錄 070）；不使用 Gazebo 真值訓練'],
  ['監督訊號', '學生輸出與教師輸出之間的尺度不變對數誤差 SILog（λ = 0.85）'],
  ['動機', '自動駕駛需要每張影像都即時判斷前方距離；學生每張 15–21 ms，與行為模仿合計約 23 ms，可跟上 15 fps（紀錄 073）'],
  ['驗證', '模擬 AbsRel 學生 0.089–0.090、教師 0.095；但實車 0.75 m 內學生高估 +79%、教師 +14%，因此地圖改用教師模型，學生只用在安全層（見 5.2、5.3 節）'],
]);
mod('(4) 重新定位與迴環修正：ORB＋PnP＋位姿圖', [
  ['輸入', '影像、深度、OpenVINS 位姿'],
  ['處理', '每移動 0.3 m 或轉 15° 存一個關鍵幀（ORB 特徵 1000 點、深度、位姿）。目前畫面與舊關鍵幀比對特徵，以 cv2.solvePnPRansac（重投影誤差 3 px、300 次迭代）求出位姿；內點 ≥ 100 且連續支持才接受為迴環。找到迴環後以稀疏 Levenberg–Marquardt 解位姿圖，修正整條軌跡並重建地圖'],
  ['開機定位', '載入地圖後每 0.5 s 與所有關鍵幀比對；在 30 s 視窗內累積多個視角，要求內點 ≥ 150、視角分布 ≥ 45°、重投影誤差 ≤ 2 px、不確定度 ≤ 0.10 m / 2°，並以深度核對（符合／不符／存疑）防止認錯'],
  ['輸出', '迴環修正量、開機錨點（TF：map → odom）'],
  ['角色', '回答「這裡我來過嗎」，消除累積誤差並讓舊地圖可重用'],
]);
mod('(5) 導航：Nav2', [
  ['輸入', '佔據格地圖、即時障礙點雲、車子位姿、使用者點選的目標'],
  ['處理', '全域規劃 NavFn（A*，不穿越未知區域）；路徑跟隨 Regulated Pure Pursuit（0.18 m/s，前視 0.35–0.9 m，不倒車）；代價地圖膨脹半徑 0.6 m，車身 0.42×0.32 m；區域代價地圖為 3×3 m 移動視窗'],
  ['輸出', '速度指令（/cmd_vel_safe）'],
  ['角色', '把「去哪裡」變成實際的行駛'],
]);
mod('(6) 安全監控：vio_guard', [
  ['輸入', '所有速度指令、VIO 輸出、感測資料時間戳'],
  ['處理', 'VIO 估計車速比指令車速高 0.15 m/s 以上（1.5 s 平均）或輸出中斷時判定失效、停車並重新定位，地圖回滾 5 s；任一感測輸入超過 1 s 沒收到則只停車等待（紀錄 145）'],
  ['輸出', '放行或攔下的馬達指令'],
  ['角色', '定位異常時避免車子依錯誤位置行駛'],
]);
mod('(7) 只看畫面自動駕駛與自動建圖', [
  ['輸入', '手機影像（行為模仿）、學生模型深度、建圖中的佔據格地圖'],
  ['處理', 'ResNet18 把畫面分成左／直／右三類；學生模型深度構成安全層，前方太近不准前進。自動建圖另有沿左牆模式：與左側障礙保持約 0.35 m、繞回原處自動停車，並以格子 BFS 前往最近的未掃描區域（紀錄 164–166，門檻沒有量測依據）'],
  ['輸出', '遙控通道的速度指令（同樣經過 vio_guard）'],
  ['角色', '沒有地圖時讓車子自己開，用於建圖圈'],
]);
c.push(H2('4.5 實作細節與團隊分工'));
c.push(TC('軟硬體平台'));
c.push(T(['類別', '內容'], [
  ['車體', 'ESP32 控制的差速小車，L298N 驅動 TT 直流馬達，沒有輪速編碼器；車身 0.42×0.32 m'],
  ['感測器', 'iPhone 14 Plus 後置相機（640×480，網頁串流）；MPU6050 IMU（ESP32 讀取，約 200 Hz）'],
  ['運算', '電腦一台，GPU 為 NVIDIA RTX 3090'],
  ['軟體', 'ROS 2 Jazzy、Gazebo Harmonic、Nav2 1.3.13、PyTorch 2.13、OpenCV 4；環境以 pixi 管理'],
  ['資料來源', '模擬：Gazebo 自建隨機室內場景與錄影；實車：2026 年 11–12 月室內房間的錄影'],
  ['程式與紀錄', 'GitHub youkiasuna/slam_demo；每次變更記錄於 docs/updates/（本報告引用的「紀錄 NNN」即此編號）'],
], [1, 5]));
c.push(TC('團隊分工'));
c.push(T(['成員', '負責模組', '具體工作', '可檢視的成果'], [
  ['高翊峰', '（請補）', '（請補）', '（請補）'],
  ['蘇峰玄', '（請補）', '（請補）', '（請補）'],
  ['許育銘', '（請補）', '（請補）', '（請補）'],
], [1, 1.5, 2.5, 2]));
c.push(TODO('（請補：每位成員具體負責的模組與成果，例如對應的程式檔或更新紀錄編號。）'));
c.push(H2('4.6 設計取捨與限制'));
c.push(B('**不加硬體**：模擬中輪速編碼器與雙目都不會在等速時發散（紀錄 058），但需要加裝硬體，只當對照組。代價是車子必須有足夠的加減速，VIO 才能維持尺度。'));
c.push(B('**深度不做尺度校正**：地板校正在近處改善（0.75 m 內 +3%），但 2–6 m 高估 +145% 以上，因此維持 DA3 原始輸出。'));
c.push(B('**ORB 而非學習式特徵**：模擬中成功率相近而 ORB 快一倍；但實車開機定位常出現「PnP 內點太少」，學習式特徵在實車是否較好沒有比較。'));
c.push(B('**開機定位偏嚴格**：多視角與深度核對是為了避免認錯位置（模擬中認錯的案例有相似特徵，紀錄 128），代價是實車耗時長、5 次沒有通過。'));
c.push(B('**可能失效的條件**：近等速行駛（尺度發散）、窄處原地轉（12-17 一次 VIO 失效）、無紋理的牆面（模擬中正對無紋理障礙的出發點需要開機盲掃）、影像或 IMU 無線傳輸延遲（12-17 同時晚到約 3 s）。'));

// ---------- 5 ----------
c.push(H1('第 5 章　實驗結果'));
c.push(H2('5.1 測試環境與指標'));
c.push(P('模擬使用 Gazebo 隨機產生的室內場景（以種子編號區分），真值只用來評分。實車在室內房間進行，沒有外部定位系統，除標明「實量」者外，實車位置與誤差都是系統自己的估計。'));
c.push(TC('評估指標'));
c.push(T(['指標', '定義', '單位／方向'], [
  ['ATE', 'SE3 對齊後，估計位置與真值位置差的均方根：√(mean‖p̂ᵢ − pᵢ‖²)', 'm，越小越好'],
  ['可用比例', '車子開始移動後，有位姿輸出的時間比例', '0–1，越大越好'],
  ['AbsRel', '深度平均相對誤差 mean(|d̂ − d| / d)', '越小越好'],
  ['δ1', 'max(d̂/d, d/d̂) < 1.25 的像素比例', '越大越好'],
  ['相對誤差中位數', '實車貼紙距離的 (估計 − 實際) / 實際 的中位數', '%，正為估太遠'],
  ['平衡準確率', '左、直、右三類召回率的平均，亂猜為 0.33', '越大越好'],
  ['成功率', '成功次數 ÷ 總測試次數 × 100%', '%'],
], [1, 3.5, 1.3]));
c.push(H2('5.2 模擬實驗'));
c.push(H3('定位：OpenVINS 與 ORB-SLAM3'));
c.push(P('同一批模擬錄影 9 次：OpenVINS 成功 8 次、ORB-SLAM3 成功 6 次；成功次數的 ATE 平均 0.244 m 對 0.243 m；可用比例 1.00 對 0.49（紀錄 006）。圖 5 是分場景的結果；ORB-SLAM3 在部分場景要很久才初始化，簡報中的單次範例到約 171 s 才有位姿。'));
c.push(...F('5_charts/01_sim_openvins_vs_orbslam3.png', '模擬：OpenVINS 與 ORB-SLAM3 的 ATE 與有定位輸出的時間比例'));
c.push(...F('10_process/D_定位速度與誤差.png', '單目、雙目、輪速編碼器在強／弱運動激勵下的誤差（模擬，紀錄 058；橫軸為每張影像處理時間，縱軸為誤差，對數刻度）'));
c.push(P('**運動激勵**：強激勵（0.05–0.32 m/s 週期加減速）時單目 ATE 0.20–0.29 m；弱激勵（0.08–0.10 m/s 近等速）時單目 3/3 發散、尺度降到 0.00；編碼器與雙目都不發散（圖 6）。等速時為什麼發散沒有另外驗證。'));
c.push(H3('深度模型'));
c.push(P('現成模型比較（紀錄 008）：DA3 Metric Large AbsRel 0.153；DA-V2 Small 0.249、Large 0.248（DA-V2 只有相對深度，以反深度仿射對齊後評分）。蒸餾後（紀錄 016，seed 42 測試錄影 1131 張，學生 3 個隨機種子）：學生 AbsRel 0.089–0.090、δ1 0.926–0.931；教師 0.095、δ1 0.908；每張延遲學生 15–21 ms、教師 50 ms。'));
c.push(H3('特徵比對'));
c.push(P('第一圈關鍵幀對第二圈畫面共 200 組（紀錄 010），位置 < 0.2 m 且角度 < 5° 算成功：ORB 成功 99%、內點中位數 544、位置誤差中位數 2.9 mm、每組 28 ms；DISK＋LightGlue 100%、517、4.2 mm、59 ms。'));
c.push(H3('自主導航'));
c.push(P('換出發點載入地圖共 7 輪（4 個地圖包、3 個出發點，紀錄 115）：7 輪全部錨定，耗時 27–78 s；28 個目標全部到達，以真值計 23 個在 0.2 m 內，碰撞 0。注意此組導航用的是模擬深度相機，不是單目深度估計。'));
c.push(H2('5.3 實車實驗'));
c.push(H3('深度量距'));
c.push(P('12-08 在房間貼 11 張標記貼紙，以 PnP 求得的距離為真值，共 732 個樣本（紀錄 089）。圖 7 為各距離區間的相對誤差中位數。0.75 m 內教師 +14%、學生 +79%；1.25–2 m 教師 +10%、學生 +9%。只有一個房間、一段錄影。'));
c.push(...F('5_charts/08_real_depth_error.png', '實車貼紙量距：各距離區間的估計誤差中位數（紀錄 089）'));
c.push(H3('建圖與迴環修正'));
c.push(P('12-02 實車錄影：迴環修正讓車子走過的格子被畫成障礙的比例由 21.7% 降到 5.4%（紀錄 080、081）。圖 8 的實車建圖一圈：回到起點時漂移 0.40 m，第 249 s 認出起點，2.2 s 內完成修正，以 1139 張深度重建地圖。12-08 建圖修正後，終點與起點距離由 0.36 m 修到 0.04 m（系統估計）。12-16 以 iPhone 14 Plus 重建兩次：第一次 108 個關鍵幀、迴環修正 0.04 m、1.0°；第二次 243 個關鍵幀、約 53 m，沒有認出回到起點，只用途中重複經過處修正 0.54 m。'));
c.push(...F('10_process/A_建圖流程時間軸.png', '實車建圖一圈的時間軸：相機畫面、DA3 深度、路線與地圖'));
c.push(...F('2_mapping/real_1202_map_before_vs_after.png', '12-02 實車：迴環修正前（左）與修正後（右）的地圖', 520));
c.push(H3('開機定位'));
c.push(P(tabRef()+'列出每一次實車開機定位。12-16 的 nav1216b、c 兩輪因使用錯誤的鏡頭而中止，不列入。'));
c.push(TC('實車開機定位逐次紀錄'));
c.push(T(['日期', '輪次', '結果', '耗時／備註', '紀錄'], [
  ['12-14', 'iPhone 14 Plus 首次', '成功', '354 s；前段深度比對「無法判斷」，過彎後通過', '123'],
  ['12-16', 'nav1216', '成功', '342 s', '128'],
  ['12-16', 'nav1216d', '成功', '374 s', '128'],
  ['12-16', 'nav1216e', '失敗', '深度核對「存疑」19 次；途中鏡頭斷線', '128'],
  ['12-16', 'nav1216f', '失敗', '「存疑」46 次；途中鏡頭斷線', '128'],
  ['12-16', 'nav1216g', '失敗', '「存疑」27 次、PnP 內點太少 39 次', '128'],
  ['12-16', 'nav1216n（新地圖）', '成功', '459 s；多數時間車子靜止', '130'],
  ['12-17', '161420', '失敗', '多視角解被深度比對擋下', '147'],
  ['12-17', '162323', '成功', '435 s', '147'],
  ['12-17', '18:15', '失敗', '約 8 分鐘沒有成功', '實車測試_2026-12-17'],
  ['12-17', '加「自動認位置」後', '成功', 'VIO 恢復後約 14 s', '實車測試_2026-12-17'],
  ['12-17', '只用一致視角版本', '成功', '55 s', '151、實車測試_2026-12-17'],
], [0.7, 1.4, 0.6, 2.6, 1.2]));
c.push(P('合計 12 次成功 7 次（58%）。各次起點與場景不同，沒有證據指出哪個改動縮短了時間。'));
c.push(H3('自主導航'));
c.push(TC('實車導航目標逐次紀錄'));
c.push(T(['日期', '目標', '結果', '說明', '紀錄'], [
  ['12-14', '(1.47, 2.96)', '中止', '約 20 s 後 VIO 被判失效', '123'],
  ['12-16', '目標 1 (1.47, 2.96)', '到達', '約 42 s，系統估計差 0.07 m，路線約 5.9 m', '128'],
  ['12-16', '目標 2 (2.43, −0.26)', '到達', '約 19 s，系統估計差 0.07 m', '128'],
  ['12-16', '回出發點 (0, 0)', '到達', '約 17 s，系統估計差 0.06 m；**實量差 0.15 m、車頭偏約 90°**', '128'],
  ['12-16', '目標 3 (6.3, 0.17)', '中止', '出發 2–3 s，VIO 速度與指令不符', '128'],
  ['12-16', '新地圖 (7.12, 1.02)', '中止', 'VIO 速度與指令不符', '130'],
  ['12-16', '新地圖 (6.63, −0.29)', '中止', '原因沒有查', '130'],
], [0.7, 1.6, 0.6, 2.8, 0.6]));
c.push(P('合計 7 個目標到達 3 個（43%）。12-17 以除錯為主，送出的目標沒有逐一記錄，不列入。回出發點時系統估計誤差 0.06 m、實量 0.15 m，表示系統自估的到達誤差不能當作實際精度。'));
c.push(...F('3_trajectory/real_nav_1216.png', '12-16 實車自主導航的系統估計軌跡（nav1216、nav1216d）'));
c.push(H3('自動駕駛建圖'));
c.push(P('12-17 共 3 次：「往未知區域偏」完成一輪建圖（路線 61.2 m、迴環漂移 1.16 m、4.3°，VIO 失效 0 次）；「沿左牆」約 135 s、20.5 m 後回到出發點附近自己停車，停車處離出發點 0.49 m；「併入找未掃描區域」版本鑽進窄處後 VIO 失效。兩種完成的方式各只有 1 次、起點不同，不能判定哪一種較好。'));
c.push(...F('2_mapping/1217_沿左牆路線.png', '12-17 沿左牆自動建圖的行駛路線（藍：軌跡；紅點：停車處）', 330));
c.push(H2('5.4 測試總表'));
c.push(TC('測試總次數、成功與失敗'));
c.push(T(['測試', '條件', '總次數', '成功', '未成功', '成功率'], [
  ['模擬自主導航', '7 輪、4 個地圖包、3 個出發點', '28 個目標', '28', '0（碰撞 0）', '100%'],
  ['模擬開機定位', '同上', '7', '7', '0', '100%'],
  ['實車開機定位', '12-14～12-17，3 張地圖', '12', '7', '5', '58%'],
  ['實車自主導航', '12-14～12-16', '7 個目標', '3', '4（3 次 VIO 失效、1 次未查）', '43%'],
  ['實車自動駕駛建圖', '12-17', '3', '2', '1（VIO 失效）', '67%'],
], [1.3, 1.9, 0.9, 0.6, 1.7, 0.7]));
c.push(H2('5.5 失敗分析'));
c.push(P('以下只寫紀錄中實際觀察到的現象；原因尚未證實者列為待驗證的假設。'));
c.push(TC('失敗案例與分析'));
c.push(T(['現象', '實際觀察', '可能原因（待驗證）'], [
  ['導航中 VIO 被判失效', '500 個前進中的 2 s 視窗：地板里程車速 / 指令 = 1.73，VIO / 地板里程 = 1.08；失效當下 VIO 比地板里程高 1.3–2.5 倍（紀錄 131）', '車子實際比指令快，使容許差距縮小；同時 VIO 本身也偏高。兩者各占多少沒有區分'],
  ['開機定位被深度核對擋下', 'nav1216e–g 的錨點都在出發點附近，但深度核對判「存疑」；離線分析 112/133 張影像的單張定位與錨點差 < 0.3 m、10°（紀錄 129）', '地圖過舊或核對規則過嚴；放寬核對會讓模擬中認錯的案例通過，沒有放寬'],
  ['鏡頭斷線後位置發散', 'nav1216e、f 途中鏡頭斷線，之後只剩 IMU，位置飄到 60 m 以上、數百 m', '斷線原因沒有查明，系統沒有警告'],
  ['窄處 VIO 失效', '失效前約 3 s 在窄處原地轉（只確認先後順序）', '已改為避開窄於 0.7 m 的地方，尚未實車驗證'],
  ['補掃撞上椅子底座', '底座低於防撞的高度門檻', '門檻已降低；一次測試在 0.15 m 停車，未確認是否碰到'],
], [1.3, 2.7, 2]));
c.push(H2('5.6 展示影片'));
c.push(TODO('（請補：展示影片的檔名或連結、錄製日期與輪次。）'));
c.push(P('建議順序：(1) 測試環境與設備；(2) 建圖過程與完成的地圖；(3) 在網頁地圖上點選目的地；(4) 車子行駛與到達；(5) 標出到達與停車位置。影片若剪輯成功片段，旁白或字幕應註明總測試次數與成功率（見 5.4 節）。'));
c.push(TODO('（請補：實車照片，含車體、手機與 ESP32 的安裝位置，加上圖說。）'));

// ---------- 6 ----------
c.push(H1('第 6 章　成果自評與未來工作'));
c.push(H2('6.1 對照原訂目標'));
c.push(TC('目標完成程度'));
c.push(T(['目標', '完成程度', '依據'], [
  ['只用手機建出室內地圖', '完成', '實車多次建圖並完成迴環修正（12-16 修正量 0.04 m、1.0°）；12-17 沿左牆自動繞行 20.5 m 後自己停下'],
  ['單目＋IMU 得到公尺尺度位置', '部分完成', '模擬全程有位置、ATE 約 0.24 m；實車導航中 VIO 失效是主要中止原因'],
  ['載入地圖後自己認出位置', '部分完成', '12 次成功 7 次，耗時 55–459 s 不等'],
  ['指定目的地自主導航', '部分完成', '模擬 28/28 到達；實車 7 個目標到達 3 個，回出發點實量誤差 0.15 m、約 90°'],
  ['行駛中不撞障礙', '部分完成', '模擬碰撞 0；實車自動行駛撞 2 次（看畫面避障 1、補掃撞椅子底座 1），修改後各只再測 1 次'],
  ['每個環節比較後再選型', '完成', '定位、深度、特徵比對、行為模仿都有同資料的對照實驗'],
], [1.6, 0.9, 3.5]));
c.push(P('整體而言，完整流程（建圖 → 存圖 → 開機定位 → 點目標導航）已在實車上跑通，但穩定性不足以視為可靠的自主導航；實車次數少、沒有定位真值，以上結果只能代表這些測試條件。'));
c.push(H2('6.2 限制'));
c.push(B('實車沒有外部定位真值，到達與誤差多為系統自估；實量只有回出發點一次。'));
c.push(B('實車樣本數少：導航 7 個目標、開機定位 12 次、深度量距一個房間。'));
c.push(B('定位、特徵比對與深度的比較多數只在模擬做過。'));
c.push(B('學生模型在模擬較好、實車近處較差的原因，以及單目等速發散的原因，都沒有實驗證實。'));
c.push(B('鏡頭看不到車身側面，側邊距離依賴已建地圖，位置漂移時可能貼太近。'));
c.push(H2('6.3 未來工作（依優先順序）'));
c.push(N('**降低導航中的 VIO 失效**（對應 5.5 第一列）：先收集已標記「真發散／誤判」的資料，再決定改 VIO 或改判斷方式；不先放寬門檻。', 'num2'));
c.push(N('**同場地多次重測並實量**：同起點、同目標重複導航，以捲尺量測停車位置，取代系統自估。', 'num2'));
c.push(N('**開機定位的穩定性**：在同一張地圖、同一起點重複測試，比較核對規則與學習式特徵（DISK＋LightGlue）在實車的差異。', 'num2'));
c.push(N('**深度模型重新比較**：保留一段不參與訓練的實車錄影，重新比較教師與學生模型，並量測學生模型近處高估對安全層的實際影響。', 'num2'));
c.push(N('**自動建圖方式比較**：手動、沿左牆、加找未掃描區域三種方式各做多次，記錄覆蓋面積、人工介入與 VIO 失效次數。', 'num2'));

// ---------- refs ----------
c.push(H1('參考文獻'));
const refs = [
  'H. Lin, S. Chen, J. Liew, D. Y. Chen, Z. Li, G. Shi, J. Feng, B. Kang. Depth Anything 3: Recovering the Visual Space from Any Views. arXiv:2511.10647, 2025.',
  'L. Yang, B. Kang, Z. Huang, Z. Zhao, X. Xu, J. Feng, H. Zhao. Depth Anything V2. NeurIPS 2024. arXiv:2406.09414.',
  'D. Eigen, C. Puhrsch, R. Fergus. Depth Map Prediction from a Single Image using a Multi-Scale Deep Network. arXiv:1406.2283, 2014.',
  'G. Hinton, O. Vinyals, J. Dean. Distilling the Knowledge in a Neural Network. NIPS 2014 Deep Learning Workshop. arXiv:1503.02531.',
  'K. He, X. Zhang, S. Ren, J. Sun. Deep Residual Learning for Image Recognition. arXiv:1512.03385, 2015.',
  'J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, L. Fei-Fei. ImageNet: A Large-Scale Hierarchical Image Database. CVPR 2009, pp. 248–255.',
  'E. Rublee, V. Rabaud, K. Konolige, G. Bradski. ORB: An Efficient Alternative to SIFT or SURF. ICCV 2011, pp. 2564–2571.',
  'M. J. Tyszkiewicz, P. Fua, E. Trulls. DISK: Learning Local Features with Policy Gradient. NeurIPS 2020. arXiv:2006.13566.',
  'P. Lindenberger, P.-E. Sarlin, M. Pollefeys. LightGlue: Local Feature Matching at Light Speed. arXiv:2306.13643, 2023.',
  'P. Geneva, K. Eckenhoff, W. Lee, Y. Yang, G. Huang. OpenVINS: A Research Platform for Visual-Inertial Estimation. ICRA 2020. https://github.com/rpng/open_vins',
  'C. Campos, R. Elvira, J. J. Gómez Rodríguez, J. M. M. Montiel, J. D. Tardós. ORB-SLAM3: An Accurate Open-Source Library for Visual, Visual-Inertial and Multi-Map SLAM. IEEE Transactions on Robotics 37(6):1874–1890, 2021.',
  'S. Macenski, F. Martín, R. White, J. Ginés Clavero. The Marathon 2: A Navigation System. IROS 2020. arXiv:2003.00368.',
  'Ren, Zhang, Liu, Gu. Real-Time Monocular 2D Occupancy Grid Mapping for Autonomous Navigation of Ground Robots. Journal of Field Robotics 43(3):1844–1860, 2025. doi:10.1002/rob.70137',
  'N. Simon, A. Majumdar. MonoNav: MAV Navigation via Monocular Depth Estimation and Reconstruction. ISER 2023. arXiv:2311.14100.',
  'R. Yonetani. Piggyback Camera. arXiv:2507.04910, 2025.',
];
refs.forEach((r, i) => c.push(new Paragraph({ children: [new TextRun({ text: `[${i + 1}] ${r}`, font: FONT, size: 20 })], spacing: { after: 80 }, indent: { left: 440, hanging: 440 } })));
c.push(P('註：[1]、[3]、[9]、[15] 的發表場合在讀到的頁面上沒有寫；[6]、[7] 只核對到書目資料。引用前請再確認。', { run: { size: 20, color: '6B7585' } }));

const numCfg = (ref) => ({ reference: ref, levels: [{ level: 0, format: LevelFormat.DECIMAL, text: '%1.', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 440, hanging: 360 } } } }] });
const doc = new Document({
  creator: '高翊峰、蘇峰玄、許育銘', title: '單目視覺慣性里程計之室內建圖與自主導航系統',
  styles: {
    default: { document: { run: { font: FONT, size: 24 } } },
    paragraphStyles: [
      { id: 'Heading1', name: 'Heading 1', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { font: FONT, size: 34, bold: true, color: '14213D' }, paragraph: { spacing: { before: 240, after: 240 }, keepNext: true, outlineLevel: 0 } },
      { id: 'Heading2', name: 'Heading 2', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { font: FONT, size: 28, bold: true, color: '14213D' }, paragraph: { spacing: { before: 280, after: 120 }, keepNext: true, outlineLevel: 1 } },
      { id: 'Heading3', name: 'Heading 3', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { font: FONT, size: 24, bold: true, color: 'B5541A' }, paragraph: { spacing: { before: 200, after: 80 }, keepNext: true, outlineLevel: 2 } },
    ],
  },
  numbering: { config: [
    { reference: 'bul', levels: [{ level: 0, format: LevelFormat.BULLET, text: '•', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 440, hanging: 280 } } } }] },
    numCfg('num'), numCfg('num2'),
  ] },
  features: { updateFields: true },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1134, bottom: 1134, left: 1134, right: 1134 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 20 })] })] }) },
    children: c,
  }],
});
Packer.toBuffer(doc).then(b => { fs.writeFileSync(OUT, b); console.log('ok', OUT, figN, 'figs', tabN, 'tables'); });
