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
const FONT = { ascii: 'Times New Roman', hAnsi: 'Times New Roman', eastAsia: '標楷體', cs: 'Times New Roman' };
const CW = 9638; // content width DXA (A4, 2 cm margins)

// inline **bold** parser
function runs(text, opts = {}) {
  const parts = text.split(/(\*\*[^*]+\*\*)/);
  return parts.filter(s => s).map(s => s.startsWith('**')
    ? new TextRun({ text: s.slice(2, -2), bold: true, font: FONT, ...opts })
    : new TextRun({ text: s, font: FONT, ...opts }));
}
const P = (t, o = {}) => new Paragraph({ children: runs(t, o.run || {}), spacing: { after: 120, line: 340 }, alignment: o.align, ...(o.p || {}) });
const CN = ['', '一', '二', '三', '四', '五', '六', '七', '八', '九', '十'];
let chap = 0, h2k = 0, h3k = 0, sec = '', figK = 0, tabK = 0, figN = 0, tabN = 0;
const H1 = (t) => { chap++; h2k = 0; h3k = 0; sec = String(chap); figK = 0; tabK = 0;
  return new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: `第${CN[chap]}章　${t}`, font: FONT })], pageBreakBefore: true }); };
const H2 = (t) => { h2k++; h3k = 0; sec = `${chap}.${h2k}`; figK = 0; tabK = 0;
  return new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: `${sec}　${t}`, font: FONT })] }); };
const H3 = (t) => { h3k++; return new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun({ text: `${sec}.${h3k}　${t}`, font: FONT })] }); };
const B = (t, lvl = 0) => new Paragraph({ numbering: { reference: 'bul', level: lvl }, children: runs(t), spacing: { after: 60, line: 320 } });
const N = (t, ref = 'num') => new Paragraph({ numbering: { reference: ref, level: 0 }, children: runs(t), spacing: { after: 60, line: 320 } });
const TODO = (t) => new Paragraph({ children: [new TextRun({ text: t, font: FONT, color: 'C2553F', bold: true })], spacing: { after: 120 } });

const border = { style: BorderStyle.SINGLE, size: 4, color: '000000' };
const borders = { top: border, bottom: border, left: border, right: border };
function T(headers, rows, widths) {
  const sum = widths.reduce((a, b) => a + b, 0);
  const w = widths.map(x => Math.round(x * CW / sum));
  w[w.length - 1] += CW - w.reduce((a, b) => a + b, 0);
  const cell = (txt, i, head) => new TableCell({
    width: { size: w[i], type: WidthType.DXA }, borders,
    shading: head ? { fill: 'D9D9D9', type: ShadingType.CLEAR, color: 'auto' } : undefined,
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: String(txt).split('\n').map(line => new Paragraph({ children: runs(line, { size: 20, bold: head || undefined }), spacing: { after: 0, line: 280 } })),
  });
  return new Table({
    width: { size: CW, type: WidthType.DXA }, columnWidths: w,
    rows: [new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, i, true)) }),
      ...rows.map(r => new TableRow({ children: r.map((c, i) => cell(c, i, false)) }))],
  });
}
const TC = (t) => { tabK++; tabN++; return new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: `表 ${sec}-${tabK}　${t}`, font: FONT, bold: true, size: 22 })], spacing: { before: 200, after: 80 }, keepNext: true }); };
const tabRef = () => `表 ${sec}-${tabK + 1}`;
const figRef = () => `圖 ${sec}-${figK + 1}`;
function F(file, cap, wpx = 600) {
  figK++; figN++;
  const p = A + file; const s = sizeOf(p);
  const h = Math.round(wpx * s.h / s.w);
  const type = p.endsWith('.jpg') ? 'jpg' : 'png';
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 160 }, children: [new ImageRun({ type, data: fs.readFileSync(p), transformation: { width: wpx, height: h }, altText: { title: cap, description: cap, name: path.basename(file) } })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 }, children: [new TextRun({ text: `圖 ${sec}-${figK}　${cap}`, font: FONT, size: 22 })] }),
  ];
}
// 甘特圖：每週一格，有紀錄的週塗色並寫筆數
function GT(g, notes) {
  const wItem = 2300, wNote = 2338, nW = g.weeks.length;
  const wWeek = Math.floor((CW - wItem - wNote) / nW);
  const widths = [wItem, ...Array(nW).fill(wWeek), CW - wItem - wNote - wWeek * nW + wNote];
  const cell = (txt, i, opt = {}) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA }, borders,
    shading: opt.fill ? { fill: opt.fill, type: ShadingType.CLEAR, color: 'auto' } : undefined,
    margins: { top: 40, bottom: 40, left: 60, right: 60 },
    children: String(txt).split('\n').map(line => new Paragraph({ alignment: opt.center ? AlignmentType.CENTER : undefined, children: runs(line, { size: 18, bold: opt.bold || undefined }), spacing: { after: 0, line: 260 } })),
  });
  const head = new TableRow({ tableHeader: true, children: [cell('工作項目', 0, { fill: 'D9D9D9', bold: true }),
    ...g.weeks.map((w, k) => cell(`W${k + 1}\n${w}`, k + 1, { fill: 'D9D9D9', bold: true, center: true })),
    cell('備註（相關紀錄）', nW + 1, { fill: 'D9D9D9', bold: true })] });
  const rows = g.rows.map((r, j) => new TableRow({ children: [cell(r.name, 0),
    ...r.counts.map((n, k) => cell(n ? String(n) : '', k + 1, { fill: n ? '9DC3E6' : undefined, center: true })),
    cell(notes[j], nW + 1)] }));
  return new Table({ width: { size: CW, type: WidthType.DXA }, columnWidths: widths, rows: [head, ...rows] });
}
const SP = () => new Paragraph({ children: [], spacing: { after: 60 } });
// ---------- references (IEEE 格式，依文中第一次出現排序) ----------
const REF = {
  piggy: 'R. Yonetani, “Piggyback Camera: Easy-to-deploy visual surveillance by mobile sensing on commercial robot vacuums,” arXiv:2507.04910, 2025.',
  mononav: 'N. Simon and A. Majumdar, “MonoNav: MAV navigation via monocular depth estimation and reconstruction,” in *Proc. Int. Symp. Exp. Robot. (ISER)*, 2023.',
  ren: 'M. Ren, X. Zhang, B. Liu, and D. Gu, “Real-time monocular 2D occupancy grid mapping for autonomous navigation of ground robots,” *J. Field Robot.*, vol. 43, no. 3, pp. 1844–1860, 2025, doi: 10.1002/rob.70137.',
  openvins: 'P. Geneva, K. Eckenhoff, W. Lee, Y. Yang, and G. Huang, “OpenVINS: A research platform for visual-inertial estimation,” in *Proc. IEEE Int. Conf. Robot. Autom. (ICRA)*, 2020, pp. 4666–4672, doi: 10.1109/ICRA40945.2020.9196524.',
  orbslam3: 'C. Campos, R. Elvira, J. J. Gómez Rodríguez, J. M. M. Montiel, and J. D. Tardós, “ORB-SLAM3: An accurate open-source library for visual, visual–inertial, and multimap SLAM,” *IEEE Trans. Robot.*, vol. 37, no. 6, pp. 1874–1890, Dec. 2021, doi: 10.1109/TRO.2021.3075644.',
  nav2: 'S. Macenski, F. Martín, R. White, and J. Ginés Clavero, “The Marathon 2: A navigation system,” in *Proc. IEEE/RSJ Int. Conf. Intell. Robots Syst. (IROS)*, 2020, pp. 2718–2725, doi: 10.1109/IROS45743.2020.9341207.',
  da3: 'H. Lin *et al.*, “Depth Anything 3: Recovering the visual space from any views,” in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2026.',
  dav2: 'L. Yang, B. Kang, Z. Huang, Z. Zhao, X. Xu, J. Feng, and H. Zhao, “Depth Anything V2,” in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 37, 2024, doi: 10.52202/079017-0688.',
  resnet: 'K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016, pp. 770–778, doi: 10.1109/CVPR.2016.90.',
  imagenet: 'J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, and L. Fei-Fei, “ImageNet: A large-scale hierarchical image database,” in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2009, pp. 248–255, doi: 10.1109/CVPR.2009.5206848.',
  disk: 'M. J. Tyszkiewicz, P. Fua, and E. Trulls, “DISK: Learning local features with policy gradient,” in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 33, 2020.',
  lightglue: 'P. Lindenberger, P.-E. Sarlin, and M. Pollefeys, “LightGlue: Local feature matching at light speed,” in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 2023, pp. 17581–17592, doi: 10.1109/ICCV51070.2023.01616.',
  orb: 'E. Rublee, V. Rabaud, K. Konolige, and G. Bradski, “ORB: An efficient alternative to SIFT or SURF,” in *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, 2011, pp. 2564–2571, doi: 10.1109/ICCV.2011.6126544.',
  eigen: 'D. Eigen, C. Puhrsch, and R. Fergus, “Depth map prediction from a single image using a multi-scale deep network,” in *Proc. Adv. Neural Inf. Process. Syst. (NIPS)*, vol. 27, 2014, pp. 2366–2374.',
  hinton: 'G. Hinton, O. Vinyals, and J. Dean, “Distilling the knowledge in a neural network,” arXiv:1503.02531, 2015.',
};
const refOrder = [];
const refNo = (k) => { if (!REF[k]) throw new Error('no ref ' + k); if (!refOrder.includes(k)) refOrder.push(k); return refOrder.indexOf(k) + 1; };
const cite = (...ks) => ks.map(k => `[${refNo(k)}]`).join('、');


const c = [];

// ---------- cover ----------
const CV = (t, size, o = {}) => new Paragraph({ alignment: o.align || AlignmentType.CENTER, spacing: { before: o.before || 0, after: o.after || 160 }, indent: o.indent, children: runs(t, { size, bold: o.bold }) });
c.push(CV('國立臺灣科技大學電機工程系', 32, { before: 1200 }));
c.push(CV('115 學年度第 1 學期實務專題', 32, { after: 400 }));
c.push(CV('專題成果報告', 36, { after: 600 }));
c.push(CV('Monocular Visual-Inertial Odometry for Indoor Mapping and Autonomous Navigation', 40, { after: 200 }));
c.push(CV('單目視覺慣性里程計之室內建圖與自主導航系統', 30, { after: 1400 }));
const IND = { left: 1000 };
c.push(new Paragraph({ indent: IND, spacing: { after: 160 }, children: [...runs('組　別：', { size: 26 }), new TextRun({ text: '（請補）', font: FONT, size: 26, color: 'C2553F' })] }));
['高翊峰', '蘇峰玄', '許育銘'].forEach((n, i) => c.push(new Paragraph({ indent: IND, spacing: { after: 160 }, children: [
  ...runs((i === 0 ? '組　員：' : '　　　　') + `姓名：${n}　　學號：`, { size: 26 }), new TextRun({ text: '（請補）', font: FONT, size: 26, color: 'C2553F' })] })));
c.push(new Paragraph({ indent: IND, spacing: { before: 400, after: 600 }, children: runs('指導老師：＿＿＿＿＿＿＿＿＿＿＿＿（簽名）', { size: 26 }) }));
c.push(CV('中華民國 115 年 12 月 18 日', 28));
// ---------- toc ----------
c.push(new Paragraph({ pageBreakBefore: true, alignment: AlignmentType.CENTER, spacing: { after: 240 }, children: runs('目錄', { size: 32, bold: true }) }));
c.push(new TableOfContents('目錄', { hyperlink: true, headingStyleRange: '1-2' }));

// ---------- 1 ----------
c.push(H1('緒論'));
c.push(H2('研究背景'));
c.push(P('本專題要回答的問題是：**只用一支手機的單目相機加上 IMU，小車能不能建出室內地圖，並自主導航到使用者指定的地點？** 使用方式是：先讓車子在室內繞一圈建出地圖並存檔；之後開機載入地圖，車子自己認出所在位置；使用者在網頁地圖上點目的地，車子規劃路線開過去。'));
c.push(H2('研究動機：為什麼只用單鏡頭＋IMU，並把運算放在電腦端'));
c.push(H3('設計動機：不使用光達與深度相機的應用情境'));
c.push(P('光達與深度相機是室內機器人建圖的常見感測器。本專題刻意不使用它們，目的是探討「只有一般相機與 IMU」時系統能做到什麼程度。以下情境都會遇到這個限制：'));
c.push(B('**沿用已經有的手機**：手機本身就有相機，不必另外購買感測器。Piggyback '+cite('piggy')+' 也是把手機裝在既有的機器人上當感測器。'));
c.push(B('**重量與體積受限的小型載具**：MonoNav '+cite('mononav')+' 的載具是 37 g 的小型無人機，只用一顆鏡頭估深度建圖。'));
c.push(B('**教學與快速原型**：車上只要手機、ESP32、IMU 與馬達驅動，零件少、接線簡單。'));
c.push(P('本專題沒有記錄各項硬體的購買金額，因此不做成本的數字比較，只說明系統組成上的簡化。', { run: { color: '6B7585' } }));
c.push(H3('為什麼運算放在電腦端'));
c.push(TC('運算放在電腦端的依據'));
c.push(T(['考量', '依據（可追溯）'], [
  ['模型需要 GPU', 'DA3 Metric Large 在 RTX 3090 上每張約 50 ms（紀錄 016）；沒有在手機或 ESP32 上執行過模型，也沒有量測'],
  ['車上只做感測與驅動', '手機只負責經網頁傳影像；ESP32 只讀 IMU、收左右輪 duty（hw/esp32_bridge.py）'],
  ['換感測器只要重新校正', 'iPhone 11 換成 iPhone 14 Plus 時，只重做相機內參與相機–IMU 校正（紀錄 122），車上程式不變'],
  ['模型更新不必改車', '深度模型、行為模仿模型的更換都在電腦端完成（紀錄 089 把實車地圖改用教師模型）'],
  ['代價：無線延遲', '影像從手機傳到電腦的延遲中位 56 ms、最慢的 10% 超過 454 ms（2.5 節）；1.3 節說明對策'],
], [1.3, 4.7]));
c.push(H2('硬體限制帶來的問題與解決方法'));
c.push(P('上述硬體選擇直接造成以下問題。'+tabRef()+'每一列由左到右是：硬體限制、造成的問題、本專題用的方法，以及實測結果；方法的細節在第二章，數據在第三章。'));
c.push(TC('硬體限制 → 問題 → 方法 → 實測'));
c.push(T(['硬體限制', '造成的問題', '解決方法', '實測結果'], [
  ['只有一顆鏡頭', '影像看不出移動了幾公尺（尺度）', '視覺慣性里程計 OpenVINS：用 IMU 加速度推出公尺尺度；建圖時讓車子加減速', '模擬強激勵 ATE 0.20–0.29 m；近等速時單目 3/3 發散（紀錄 058）'],
  ['沒有光達、深度相機', '不知道牆與障礙物多遠，無法建地圖', '單目公尺深度模型 DA3，逐像素估距離後投影成 2D 佔據格', '實車 0.75 m 內高估約 14%（紀錄 089）'],
  ['定位只靠相機＋IMU', '誤差隨距離累積，繞一圈回到起點地圖對不起來', '外觀迴環（ORB＋PnP）與位姿圖修正', '走過的格子被畫成障礙 21.7% → 5.4%（紀錄 080、081）'],
  ['沒有 GPS 或外部定位', '開機時不知道自己在舊地圖的哪裡', '關鍵幀比對做開機定位，加多視角與深度核對避免認錯', '12 次成功 7 次，耗時不穩定'],
  ['車上沒有算力，靠無線傳輸', '影像與 IMU 延遲、偶爾停住；定位可能因此失效', 'vio_guard：感測資料超過 1 s 沒到就停車等待；VIO 異常就停車並重新定位', '12-17 一次資料同時晚到約 3 s（紀錄 144、145）'],
  ['沒有輪速編碼器', '不知道實際車速，指令與實際不一致', '地板視覺里程估計車速，提供給 OpenVINS 與安全監控', '地板里程車速 / 指令 = 1.73（紀錄 131）'],
  ['自動駕駛需要即時深度', 'DA3 每張 50 ms，不夠快', '知識蒸餾出學生模型（每張 15–21 ms），只用在安全層', '學生模型近處高估較多，所以地圖仍用 DA3（紀錄 089）'],
], [1.1, 1.5, 2.1, 1.7]));

c.push(H2('文獻回顧'));
c.push(P('與本專題相關的研究可分成四類，以下只寫各論文本文中描述的做法與評估方式。'));
c.push(B('**單目建圖與導航**：Ren 等人 '+cite('ren')+' 以 VINS-Mono 的稀疏特徵點建立 2D 佔據格，以平面圖畫出的理想地圖計算地圖的 precision 與 recall，並比較有無迴環的差異，導航只在模擬中測試；MonoNav '+cite('mononav')+' 以 ZoeDepth 估計深度並融合成 TSDF 三維地圖，在 37 g 無人機上跑 15 趟（撞 1 次），並與 NoMaD 在 5 個環境各跑 3 次比較。'));
c.push(B('**視覺慣性定位**：OpenVINS '+cite('openvins')+' 以滑動視窗卡爾曼濾波（MSCKF）融合相機與 IMU；ORB-SLAM3 '+cite('orbslam3')+' 以關鍵幀最佳化處理視覺與視覺慣性 SLAM，並支援多地圖。兩篇都在 EuRoC 等公開資料集上以軌跡誤差評估，OpenVINS 另以不同路段長度的相對位姿誤差（RPE）比較，並把每個演算法重複執行 10 次。'));
c.push(B('**導航框架與手機感測**：Nav2 '+cite('nav2')+' 以行為樹組合路徑規劃、控制與恢復行為；Piggyback '+cite('piggy')+' 把手機裝在掃地機器人上，以手機 IMU 與神經網路做慣性導航並標出物品位置。'));
c.push(B('**單目深度估計**：Depth Anything 3 '+cite('da3')+' 以單一 Transformer 從任意張數的影像（有無相機位姿皆可）估計深度與幾何；Depth Anything V2 '+cite('dav2')+' 先在合成資料上訓練大型教師模型，再用教師模型為大量未標註的真實影像產生偽標籤，以此訓練較小的學生模型。'));
c.push(P(tabRef()+'從載具、定位、地圖與實機導航四方面比較三篇相近研究與本專題。'));
c.push(TC('相近研究比較'));
c.push(T(['研究', '載具', '定位', '地圖', '實機導航', '與本專題的關係'], [
  ['Ren et al., JFR 2025 '+cite('ren'), '地面機器人', 'VINS-Mono（單目＋IMU）', '特徵點 → 2D 佔據格', '只在模擬', '題目最接近；地圖只用稀疏特徵點'],
  ['MonoNav, ISER 2023 '+cite('mononav'), '37 g 無人機', '光流里程計', '深度模型 → 3D', '有，15 趟', '同樣用單目深度建圖，定位方式不同'],
  ['Piggyback, arXiv 2025 '+cite('piggy'), '掃地機器人', '手機 IMU＋神經網路', '物品位置', '無', '同樣把手機裝在機器人上'],
  ['本專題', '小車＋手機', 'OpenVINS（單目＋IMU）', 'DA3 深度 → 2D 佔據格', '有', '—'],
], [1.5, 1, 1.4, 1.4, 0.8, 1.8]));
c.push(P('研究內容依各論文本文整理（report_assets/同類論文圖表對照.md）；載具與場地不同，只比做法、不比數字。'));
c.push(H2('使用的開源程式與模型（別人做的部分）'));
c.push(P(tabRef()+'列出本專題直接使用、修改或作為起點的開源程式與預訓練模型。版本取自 third_party 目錄的 git commit 與 pixi.lock；授權取自各專案 LICENSE 或模型頁，標「未查」者尚未核對。'));
c.push(TC('開源程式與模型'));
c.push(T(['名稱', '作者／維護者', '網址', '版本', '授權', '本專題的用法'], [
  ['OpenVINS '+cite('openvins'), 'RPNG, University of Delaware', 'github.com/rpng/open_vins', 'commit 6948812', 'GPL-3.0', '修改：6 個補丁'],
  ['ORB-SLAM3 '+cite('orbslam3'), 'UZ-SLAMLab, Universidad de Zaragoza', 'github.com/UZ-SLAMLab/ORB_SLAM3', 'commit 4452a3c', 'GPL-3.0', '對照組，加 1 個補丁'],
  ['Nav2 '+cite('nav2'), 'Open Navigation', 'ros-jazzy-nav2-bringup', '1.3.13', '未查', '直接使用，參數自調'],
  ['DA3 Metric Large '+cite('da3'), 'Depth Anything 3 團隊', 'Hugging Face depth-anything/DA3METRIC-LARGE', '預訓練權重', 'Apache-2.0', '直接推論（教師模型、實車地圖）'],
  ['Depth Anything V2 Small '+cite('dav2'), 'Depth Anything 團隊', 'Hugging Face depth-anything/Depth-Anything-V2-Small-hf', '預訓練權重', 'Apache-2.0', '學生模型的起點'],
  ['Depth Anything V2 Base / Large', '同上', '同上', '預訓練權重', 'CC-BY-NC-4.0', '只用於比較'],
  ['ResNet18 '+cite('resnet'), 'torchvision', 'pytorch.org/vision', 'ImageNet 權重 '+cite('imagenet'), '未查', '行為模仿的起點'],
  ['kornia（DISK '+cite('disk')+'、LightGlue '+cite('lightglue')+'）', 'kornia 團隊', 'github.com/kornia/kornia', '0.8.2', '未查', '只做比較，沒有採用'],
  ['OpenCV', 'OpenCV 團隊', 'opencv.org', '4.x', '未查', 'ORB 特徵 '+cite('orb')+'、PnP 求解函式'],
  ['ROS 2 Jazzy、RViz、Gazebo Harmonic', 'Open Robotics 等', 'ros.org、gazebosim.org', 'Jazzy / Harmonic', '未查', '通訊框架、視覺化、模擬'],
], [1.3, 1.3, 1.6, 1, 0.8, 1.6]));
c.push(H2('專題貢獻（我們做的部分）'));
c.push(TC('本專題自行完成的部分'));
c.push(T(['類別', '項目', '程式', '紀錄'], [
  ['修改開源程式', 'OpenVINS 6 個補丁：ROS 2 Jazzy 移植、靜止提示、原地轉提示、零速輸出、偏差先驗、輪速輸入', 'patches/open_vins_*.patch', '—'],
  ['訓練模型', '學生深度模型：用 DA3 標註 17764 張（含實車 1439 張），以 SILog 損失 '+cite('eigen')+' 做知識蒸餾 '+cite('hinton')+'；作法同 '+cite('dav2')+' 以教師模型的偽標籤訓練學生模型', 'depth/distill/train.py', '016、070'],
  ['訓練模型', '行為模仿：錄人遙控的畫面與按鍵，訓練 ResNet18 判斷左／直／右', 'drive/train_policy.py', '073、083'],
  ['自行開發', '重新定位、外觀迴環偵測、開機定位', 'nav/relocalizer.py', '081、100'],
  ['自行開發', '位姿圖最佳化（迴環修正）', 'nav/posegraph.py', '081'],
  ['自行開發', '即時深度節點、佔據格建圖', 'depth/live_depth_node.py、nav/live_mapper.py、mapping/occupancy.py', '—'],
  ['自行開發', 'VIO 安全監控', 'nav/vio_guard.py', '145'],
  ['自行開發', '只看畫面自動駕駛、沿左牆自動建圖、找未掃描區域', 'drive/', '164–166'],
  ['自行開發', '手機串流、ESP32 橋接、啟動頁與遙控網頁', 'phone/、hw/', '079、147'],
  ['自行開發', 'ESP32 韌體（IMU 讀取、UDP、馬達 PWM）', 'firmware/esp32_car/', '—'],
  ['自行開發', '模擬場景、評估與畫圖工具', 'sim/、tools/', '—'],
  ['實驗設計', '每個環節都在相同資料上比較兩種以上做法；實車用貼紙量距驗證深度', '—', '006、008、010、089'],
], [1, 2.8, 1.8, 0.8]));
c.push(P('既有研究已證明「單目＋IMU 建 2D 地圖」與「單目深度建圖導航」各自可行，但 Ren 等人的地圖只用稀疏特徵點、導航只在模擬，MonoNav 的定位不是視覺慣性。開源的 OpenVINS、DA3 與 Nav2 提供了定位、深度與導航的基礎，但它們之間的整合、迴環修正、開機定位與安全監控沒有現成方案，這些是本專題自己完成的部分。'));

// ---------- 2 ----------
c.push(H1('系統架構'));
c.push(H2('系統輸入、輸出與兩項任務'));
c.push(TC('系統的輸入與輸出'));
c.push(T(['項目', '內容'], [
  ['輸入', '車上手機（iPhone 14 Plus）後鏡頭 640×480 影像，15 Hz；車上 ESP32 讀取的 MPU6050 IMU，約 200 Hz'],
  ['輸出', '2D 佔據格地圖、車子在地圖上的位置與朝向、送給馬達的左右輪 duty'],
  ['使用者操作', '啟動頁選擇建新地圖或載入舊地圖；遙控網頁可搖桿遙控、在地圖上點目標、停車'],
], [1, 5]));
c.push(N('**建圖**：車子（由搖桿或自動駕駛）在室內繞一圈，回到走過的地方時做迴環修正，產出地圖包（佔據格地圖與關鍵幀）。'));
c.push(N('**指定目的地導航**：載入地圖包後開機定位，使用者在地圖上點目標，由 Nav2 規劃路線並控制車子到達。'));
c.push(H2('硬體'));
c.push(P(''+figRef()+' 是實車左前方的照片：手機用夾具立在車頭，後鏡頭朝前；L298N 在手機後方，兩顆 18650 在中間，ESP32 與 MPU6050 插在後段的麵包板上。'));
c.push(...F('13_car/car_overview.jpg', '實車外觀（左前方），框出 L298N、ESP32 與 MPU6050'));
c.push(P(''+figRef()+' 是同一塊麵包板從正前方看的近照，MPU6050 緊接在 ESP32 前方。'));
c.push(...F('13_car/car_esp32_mpu.jpg', 'ESP32 與 MPU6050 近照（正前方）', 420));
c.push(TC('硬體元件'));
c.push(T(['位置', '元件', '用途'], [
  ['車上', 'iPhone 14 Plus（後鏡頭）', '拍攝影像 640×480、15 Hz，經瀏覽器網頁傳到電腦'],
  ['車上', 'ESP32', '讀取 IMU、經 UDP 收發資料、輸出馬達 PWM'],
  ['車上', 'MPU6050 IMU', '加速度與角速度，約 200 Hz'],
  ['車上', 'L298N 馬達驅動＋TT 直流馬達', '差速驅動，左右輪各一；沒有輪速編碼器'],
  ['車上', '電源', '馬達：2 顆 18650 串聯；ESP32：行動電源（紀錄 123）'],
  ['電腦端', '電腦（GPU：NVIDIA RTX 3090）', '執行所有 ROS 2 節點與模型'],
  ['網路', 'WiFi 路由器', '手機連 5 GHz、ESP32 連 2.4 GHz（docs/HARDWARE.md）'],
], [0.8, 2, 3.2]));
c.push(P('車身範圍 0.265 × 0.16 m（手機左右端各離中線 8 cm）、輪距 0.245 m、後輪半徑 0.031 m（hw/car.yaml，實量）；規劃用的車寬左右各多留 3 cm（紀錄 150）。手機與 MPU6050 都剛性固定在車上，因為相機–IMU 之間的相對位置是固定參數。'));
c.push(H2('軟體：各模型的功用'));
c.push(P('系統裡有五個模型或演算法核心，各自回答一個問題。'+tabRef()+'列出它們的功用、輸入輸出與來源；每個模組的細節接在表後。'));
c.push(TC('各模型的功用'));
c.push(T(['模型', '回答的問題', '輸入', '輸出', '來源'], [
  ['OpenVINS', '我在哪？', '影像、IMU、地板里程車速', '車子位姿，約 38 Hz', '開源，修改'],
  ['DA3 Metric Large（教師模型）', '前面東西多遠？', '影像、相機內參', '每個像素的距離（公尺），約 4.8 Hz', '開源，直接推論'],
  ['ORB＋PnP＋位姿圖', '這裡我來過嗎？', '影像、深度、位姿', '迴環修正量、開機錨點', '自行開發'],
  ['學生深度模型', '前方是否太近？（快速版）', '影像', '深度', '自行蒸餾'],
  ['ResNet18 行為模仿', '沒有地圖時往哪走？', '影像', '左／直／右', '自行訓練'],
], [1.6, 1.3, 1.5, 1.6, 0.9]));
const mod = (name, rows) => { c.push(H3(name)); c.push(T(['項目', '說明'], rows, [1, 5])); c.push(SP()); };
mod('OpenVINS：視覺慣性里程計', [
  ['處理', 'MSCKF 濾波：追蹤影像特徵點，與 IMU 積分一起估計位置、速度、朝向與 IMU 偏差；滑動視窗濾波：只保留最近一段時間的相機位姿，較早的狀態移出視窗後不再修改'],
  ['角色', '建圖、迴環與導航都依賴它的位姿'],
]);
mod('DA3 與佔據格建圖', [
  ['處理', 'DA3 Metric 的輸出是標準焦距 300 px 下的深度，乘以 mean(fx, fy)/300 換成公尺（換算寫在 depth/da3_model.py；'+cite('da3')+' 論文本文沒有描述 Metric 版本與此換算）；live_mapper 依「拍下這張影像時」的位姿，把每個像素投影到地面平面並更新佔據格的 log-odds（高於 0.6 為障礙、低於 −0.6 為空地）'],
  ['角色', '產生導航用的地圖；同時輸出前方障礙點雲給 Nav2 的區域代價地圖'],
]);
mod('知識蒸餾：學生深度模型', [
  ['教師／學生', '教師：DA3 Metric Large（每張約 50 ms）。學生：Depth-Anything-V2-Small（本專題計算為 24.8 M 參數，紀錄 016；'+cite('dav2')+' 原文寫 25M），輸入 392×294'],
  ['資料與監督', '教師標註的 17764 張影像（模擬 16325、實車 1439）；損失為學生與教師輸出之間的 SILog '+cite('eigen')+'；λ = 0.85 是本專題的設定（depth/distill/train.py），λ = 0.95、0.99 的 AbsRel 相近，λ = 1 不採用（紀錄 016）；不用 Gazebo 真值訓練。教師標註、學生學習的作法與 '+cite('dav2')+' 相同；蒸餾一詞取自 '+cite('hinton')+'，但 '+cite('hinton')+' 處理的是分類問題的軟標籤，本專題是深度回歸'],
  ['動機與驗證', '學生每張 15–21 ms，與行為模仿合計約 23 ms，跟得上 15 fps；但實車 0.75 m 內高估 +79%（教師 +14%），因此只用在自動駕駛的安全層'],
]);
mod('重新定位、外觀迴環與開機定位', [
  ['關鍵幀', '每移動 0.3 m 或轉 15° 存一個：ORB 特徵 1000 點、深度、位姿'],
  ['迴環', '目前畫面與舊關鍵幀比對特徵，以 PnP（RANSAC，重投影誤差 3 px）求位姿；內點 ≥ 100 才接受。找到迴環後以位姿圖修正整條軌跡並重建地圖'],
  ['開機定位', '每 0.5 s 與所有關鍵幀比對；30 s 內累積多個視角，要求內點 ≥ 150、視角分布 ≥ 45°、重投影誤差 ≤ 2 px，並以深度核對避免認錯'],
]);
mod('只看畫面自動駕駛與自動建圖', [
  ['處理', 'ResNet18 判斷左／直／右，學生模型深度構成安全層（前方太近不准前進）。自動建圖另有沿左牆模式：與左側障礙保持約 0.35 m、繞回原處自動停車，並前往最近的未掃描區域（門檻沒有量測依據）'],
  ['角色', '沒有地圖時讓車子自己開；指令同樣經過安全監控'],
]);
c.push(H2('建圖與迴環修正流程'));
c.push(P(''+figRef()+' 是實車建圖一圈的時間軸，每一列依序是相機畫面、DA3 深度、目前的路線與地圖。回到起點時位置已漂移 0.40 m；系統在第 249 s 認出起點，2.2 s 內完成修正，再用 1139 張深度重建整張地圖。'));
c.push(...F('10_process/A_建圖流程時間軸.png', '實車建圖一圈的時間軸：相機畫面、DA3 深度、路線與地圖'));
c.push(P('外觀迴環用的是 2.3.4 節的 ORB '+cite('orb')+'＋PnP：車子經過走過的地方時，拿目前畫面和當時存的關鍵幀比對特徵點，求出兩者的相對位姿；內點夠多才接受。接受的迴環加進位姿圖，最佳化後修正整條軌跡，再用修正後的位姿重建地圖。'+figRef()+' 是修正後的地圖與沿途畫面的對照；比對方法的比較見 3.4 節。'));
c.push(...F('10_process/B_地圖與畫面對照.png', '12-08 修正後的地圖與沿途畫面對照（路線顏色代表時間）'));
c.push(H2('資料傳輸'));
c.push(P(figRef()+' 是實車的資料流。車上的手機與 ESP32 透過 WiFi 把資料送到電腦，電腦上的 ROS 2 節點彼此以主題（topic）交換資料，最後的馬達指令再經 WiFi 送回 ESP32。'+tabRef()+'的頻率與延遲是從 12-16 實車錄影 nav1216d（約 880 s）的時間戳量測（report_assets/12_env/measure_latency.py）。'));
c.push(...F('7_diagrams/system_dataflow_zh.png', '實車系統資料流：車上硬體經 WiFi 與實驗室電腦的 ROS 2 節點交換資料', 640));
c.push(TC('各段資料傳輸（12-16 nav1216d 量測）'));
c.push(T(['路段', '方式', '頻率', '延遲（時間戳到電腦收到）'], [
  ['手機 → 電腦：影像', 'HTTPS／WebSocket，JPEG 品質 0.85（phone_bridge）', '15 Hz，約 1.1–1.6 MB/s', '中位 56 ms，最慢 10% 超過 454 ms'],
  ['ESP32 → 電腦：IMU', 'UDP，多筆 IMU 打包成一個封包（esp32_bridge）', '約 197 Hz，遺失封包 0', '中位 32 ms（含打包等待）；最短往返 3.0–3.2 ms'],
  ['電腦內部：位姿', 'ROS 2 主題 /slam/odom', '約 38 Hz', '晚於位姿時間戳中位 43 ms'],
  ['電腦內部：Nav2 → 安全監控 → 橋接', '/cmd_vel_nav → /cmd_vel_safe → /cmd_vel', '20 Hz', '兩段合計中位約 1.8 ms'],
  ['電腦 → ESP32：馬達', 'UDP，16 bytes：序號＋左右輪 duty', '20 Hz', 'ESP32 超過 300 ms 沒收到就停車'],
], [1.6, 2.2, 1.3, 1.9]));
c.push(H2('時序：每個模型需要哪些資料、什麼時候算'));
c.push(P(figRef()+' 以 600 ms 為例畫出各模組的時間關係。相機每 67 ms 拍一張，傳到電腦約 56 ms；OpenVINS 結合同一段時間的 IMU 輸出位姿；DA3 不是每張都算，約每 0.2 s 取最新一張推論 50 ms；建圖用深度與「該影像時刻」的位姿更新格子；Nav2 每 50 ms 算一次速度，經安全監控後由橋接節點送出。'));
c.push(...F('12_env/timing_sequence.png', '實車資料時序（頻率與傳輸延遲為 12-16 錄影量測；DA3 推論時間 50 ms 為模擬量測；建圖整合時機依程式邏輯繪製）'));
c.push(TC('每個模組需要的資料'));
c.push(T(['模組', '需要的資料', '更新時機', '輸出'], [
  ['OpenVINS', '影像 15 Hz、IMU 200 Hz、地板里程車速', '每張影像', '位姿約 38 Hz'],
  ['DA3 深度節點', '最新一張影像、相機內參', '前一張算完就取最新影像（約 4.8 Hz）', '深度圖、障礙點雲'],
  ['佔據格建圖', '深度、該影像時刻的位姿（TF）', '每張深度', '/map，1 Hz 發布'],
  ['重新定位', '影像、深度、位姿', '每 0.3 m／15° 存關鍵幀；開機時每 0.5 s 比對', '迴環修正、開機錨點'],
  ['Nav2', '地圖、障礙點雲、位姿、目標', '控制器 20 Hz；全域路徑約 1 Hz', '速度指令'],
  ['vio_guard', '速度指令、VIO、地板里程、各感測資料的到達時間', '每個指令；狀態 10 Hz', '放行或改送 0'],
  ['學生模型＋ResNet18', '最新一張影像', '每張約 23 ms', '左／直／右、前方距離'],
], [1.3, 2.2, 1.9, 1.2]));
c.push(H2('ROS 2 與 RViz 的角色'));
c.push(P('**ROS 2 Jazzy** 是整個系統的通訊框架：每個功能是一個節點，節點之間透過主題傳資料，座標關係由 TF 樹管理。TF 樹為 map → odom → base_link → 相機／IMU：odom → base_link 由 VIO 提供，map → odom 由重新定位的修正量決定，base_link 到相機、IMU 的固定關係由 hw/car.yaml 產生。'));
c.push(TC('主要節點與主題'));
c.push(T(['節點', '訂閱', '發布'], [
  ['phone_bridge', '（手機網頁）', '/camera/image_raw、/camera/camera_info'],
  ['esp32_bridge', '/cmd_vel', '/imu/data'],
  ['OpenVINS（ov_msckf）＋slam_tf_bridge', '影像、IMU、車速', '/slam/odom、TF'],
  ['live_depth_node', '影像', '深度、/camera/obstacle_points'],
  ['live_mapper', '深度、TF', '/map'],
  ['relocalizer', '影像、深度、位姿', '/reloc/correction、/reloc/anchor'],
  ['Nav2', '/map、障礙點雲、TF、/goal_pose', '/plan、/cmd_vel_nav → /cmd_vel_safe'],
  ['vio_guard', '/cmd_vel_safe、/cmd_vel_teleop、VIO', '/cmd_vel、/vio_guard/state'],
  ['teleop_web（遙控網頁）', '/map、位姿、/plan', '/cmd_vel_teleop、目標'],
], [1.8, 2.2, 2.2]));
c.push(P('**RViz** 是 ROS 2 的視覺化工具，本專題用來即時檢查系統狀態（nav/config/slam_demo.rviz）：建圖結果（/map）、全域與區域代價地圖、全域路徑（/plan）與局部路徑、深度障礙點雲、SLAM 位姿（/slam/odom）、相機畫面、車體範圍與目標。'));
c.push(...F('6_more/real_1214_replay_rviz.png', 'RViz 畫面（12-14 錄影重播時截取，只當介面示意）', 520));
c.push(H2('送給馬達的訊號與軌跡呈現'));
c.push(P('速度指令的路徑是：Nav2 控制器（或遙控網頁、自動駕駛）輸出前進速度 v 與轉向角速度 ω → vio_guard 檢查定位是否正常 → /cmd_vel → esp32_bridge 依差速運動學換成左右輪 duty（−1～1）→ UDP 封包送到 ESP32 → ESP32 輸出 PWM 給 L298N 驅動左右馬達。'));
c.push(TC('指令換算'));
c.push(T(['步驟', '內容'], [
  ['差速運動學', '左輪速 = v − ω × 輪距 / 2，右輪速 = v + ω × 輪距 / 2（輪距 0.245 m）'],
  ['換成 duty', '輪速 ÷ duty 全開時的輪速（實車設定 0.25 m/s），限制在 −1～1；沒有編碼器，duty 與輪速視為線性'],
  ['靜摩擦補償', '非零 duty 映射到 0.687～1（輪子剛開始轉的 duty，hw/car.yaml），指令接近 0 時直接給 0'],
  ['保護', 'esp32_bridge 超過 0.5 s 沒收到 /cmd_vel 就送 0；ESP32 超過 300 ms 沒收到封包就停車'],
], [1.2, 4.8]));
c.push(P('**duty 與 PWM**：duty 就是 PWM 的工作週期。ESP32 以 20 kHz、10 bit 的 PWM 輸出到 L298N 的 ENA／ENB 腳位（寫入值＝|duty|×1023），duty 的正負號決定 IN1／IN2（IN3／IN4）的高低，也就是馬達正轉或反轉（firmware/esp32_car/esp32_car.ino）。'));
c.push(P('**軌跡呈現**：OpenVINS 的位姿在 RViz 中顯示為車子沿途的位置箭頭，遙控網頁則把位姿畫在地圖上；每輪的估計軌跡另存成 TUM 格式（slam_base.tum），事後畫成軌跡圖（例如 3.7 節的實車導航軌跡）。這些軌跡都是系統的估計值，實車沒有外部真值。'));
c.push(H2('實際操作畫面與操作流程'));
c.push(...F('6_more/launcher_page.png', '啟動頁：輸入 ESP32 位址，選擇建新地圖、載入建好的地圖或看畫面自動避障（IP 已遮蔽）', 520));
c.push(...F('6_more/real_1214_replay_web_dashboard.png', '遙控網頁：定位狀態、地圖與規劃路線、車上畫面、搖桿與停車鍵（12-14 錄影重播時截取）', 300));
c.push(...F('7_diagrams/system_workflow.png', '操作流程（網頁啟動）', 400));
c.push(...F('10_process/C_模式運作矩陣.png', '各運作模式啟用的模組（深藍：運作；淺藍：部分運作；灰：不運作）'));

// ---------- 3 ----------
c.push(H1('實驗數據'));
c.push(H2('研究方法、範圍、評估指標與成功判準'));
c.push(B('室內平地、2D 地圖；輪速編碼器與雙目只在模擬當對照組，實車不加裝。'));
c.push(B('模擬（Gazebo）提供的真值只用於評分與資料收集時的駕駛，不進入定位或導航。'));
c.push(TC('成功判準'));
c.push(T(['任務', '判定方式', '限制'], [
  ['導航到達', 'Nav2 判定車子距目標 ≤ 0.1 m（xy_goal_tolerance），不要求朝向', '實車用系統自估的位置，沒有外部真值'],
  ['模擬導航精度', '以 Gazebo 真值計算停車位置距目標 ≤ 0.2 m', '只在模擬'],
  ['開機定位成功', '重新定位模組在地圖上錨定（通過多視角一致性與深度核對）', '實車沒有真值核對錨定是否正確'],
  ['建圖完成', '繞行一圈並完成迴環修正，產出地圖包', '地圖品質以「走過的格子被畫成障礙的比例」間接評估，並與 Polycam 掃描平面圖比較（3.6 節）'],
], [1.2, 2.6, 2.2]));
c.push(TC('評估指標'));
c.push(T(['指標', '定義', '方向'], [
  ['ATE', 'SE3 對齊後，估計位置與真值位置差的均方根', 'm，越小越好'],
  ['RPE（每 1 m）', '估計軌跡與真值每走 1 m 的相對位移誤差的均方根（evo，tools/eval_slam.py）；只看局部漂移', 'm，越小越好'],
  ['可用比例', '車子開始移動後，有位姿輸出的時間比例', '越大越好'],
  ['AbsRel', '深度平均相對誤差 mean(|d̂ − d| / d)', '越小越好'],
  ['δ1', 'max(d̂/d, d/d̂) < 1.25 的像素比例', '越大越好'],
  ['走過的格子被畫成障礙的比例', '車子實際走過的位置落在障礙格的比例；走得過去的地方不該是障礙，比例越低表示疊圖錯位越少（間接指標）', '越小越好'],
  ['平衡準確率', '左、直、右三類召回率的平均，亂猜為 0.33', '越大越好'],
], [1, 3.8, 1.2]));

c.push(H2('實測環境：實驗室地圖與障礙區域'));
c.push(P('實車測試都在同一間實驗室進行。'+figRef()+' 是 12-17 建好的地圖（map_1217_1701_scan_1217_192029），橘框 O1–O4 是室內主要的障礙區域。以下面積由地圖格子計算（每格 0.05 m），是系統估計值；房間尺寸另見 3.2.1 節的掃描。'));
c.push(...F('12_env/lab_map_obstacles.png', '實驗室地圖與主要障礙區域（系統估計；黑：障礙、白：空地、灰：沒看過；紅星：出發點）'));
c.push(TC('場地面積'));
c.push(T(['項目', '地圖估計', '實量'], [
  ['已知範圍（外框）', '9.95 × 7.90 m＝78.6 m²', '（請補：房間長 × 寬）'],
  ['空地', '34.0 m²（43%）', '（請補）'],
  ['障礙（含牆與家具）', '22.1 m²（28%）', '（請補）'],
  ['沒看過', '22.5 m²（29%）', '—'],
], [2, 2.5, 2.5]));
c.push(TC('主要障礙區域'));
c.push(T(['編號', '實物', '框的大小（地圖估計）', '框內障礙格面積', '實量大小'], [
  ['O1', '（請補）', '2.55 × 2.55 m', '2.52 m²', '（請補）'],
  ['O2', '（請補）', '1.25 × 2.60 m', '1.56 m²', '（請補）'],
  ['O3', '（請補）', '1.60 × 2.40 m', '2.65 m²', '（請補）'],
  ['O4', '（請補）', '1.40 × 1.30 m', '1.24 m²', '（請補）'],
], [0.7, 1.5, 1.7, 1.4, 1.5]));
c.push(P('障礙區域的框是依地圖手動框選（report_assets/12_env/make_lab_map.py），不是自動偵測；請依實物修正框的位置與名稱。', { run: { color: '6B7585', size: 20 } }));
c.push(H3('Polycam 掃描'));
c.push(P('另以手機 App Polycam 掃描實驗室，得到 66.6 萬個頂點的三維模型（outputs/lab_scan/lab_mesh_mesh.ply）。tools/lab_scan_plan.py 以朝上的面擬合地板（傾斜 0.56°，已轉正）、以牆面法向量轉正方向，再投影成俯視圖（'+figRef()+'）。圖中的 O1–O4 是把地圖上的框依 3.6 節的對齊結果轉到掃描座標。掃描只用來畫示意圖與評估地圖，不進入定位或導航。'));
c.push(...F('12_env/lab_scan_topview.png', '實驗室俯視圖（Polycam 掃描，去掉 2.2 m 以上；橘框：地圖上的 O1–O4；紅星：地圖的出發點）'));
c.push(TC('Polycam 掃描量得的房間尺寸'));
c.push(T(['項目', '掃描', '組員估計（未用捲尺）', '捲尺實量'], [
  ['長邊（圖中橫向）', '8.2–8.4 m；右側凹入處 8.8 m', '約 7 m', '（請補）'],
  ['短邊（圖中縱向）', '6.1 m（左端，近門）～6.4 m（右端）', '約 6 m', '（請補）'],
  ['天花板高', '3.37 m', '—', '（請補）'],
], [1.4, 2.6, 1.3, 1.1]));
c.push(P('尺寸取 2.5–3.1 m 高（高於櫃子）的牆面點，每隔 1–2 m 量一次兩端牆的距離（outputs/lab_scan/plan/summary.json）。短邊兩端差 0.35 m，可能是房間本身不是矩形，也可能是掃描的誤差；掃描的公尺尺度也沒有用捲尺核對過。組員估計房間約 6 × 7 m：短邊與掃描差 2–7%，長邊差 17–20%。若只是掃描尺度不準，兩個方向應該差同樣的比例，所以兩者量的可能不是同一條線（掃描在 x＝−2 m 那條切片的長邊只到 7.05 m，中途被高於 2.5 m 的物體擋住，summary.json）。這點待用捲尺沿圖中同一條線實量確認。'));
c.push(H2('測試條件'));
c.push(TC('實車測試條件'));
c.push(T(['日期', '手機', '內容', '紀錄'], [
  ['12-02', 'iPhone 11', '建圖錄影（迴環修正前後比較）', '080、081'],
  ['12-08', 'iPhone 11', '建圖（地圖包 full093）；貼紙量距驗證深度', '089'],
  ['12-14', 'iPhone 14 Plus', '換手機後首次導航測試', '122、123'],
  ['12-16', 'iPhone 14 Plus', '開機定位與自主導航；重建地圖', '128–132'],
  ['12-17', 'iPhone 14 Plus', '自動駕駛建圖、開機定位、避障', '141–169'],
], [0.8, 1.2, 3, 1]));
c.push(P('實車沒有外部定位系統；除另外註明「實量」者外，位置與誤差都是系統自己的估計。'));

c.push(H2('元件比較與選擇依據'));
c.push(P(tabRef()+'整理每個環節比較過的方案；各列的測試資料不同，數字只能在同一列內比較。'));
c.push(TC('各環節的選擇與依據'));
c.push(T(['環節', '採用', '對照', '依據（同一份資料）', '選擇理由'], [
  ['定位', 'OpenVINS', 'ORB-SLAM3', '模擬 9 次：ATE 0.244 對 0.243 m；成功 8/9 對 6/9；可用比例 1.00 對 0.49（紀錄 006）', '精度相近，但導航每一刻都需要位置'],
  ['深度模型', 'DA3 Metric Large', 'DA-V2 Small / Large', '模擬 AbsRel 0.153 對 0.249 / 0.248（紀錄 008）', '直接輸出公尺且誤差最小'],
  ['深度分工', '地圖用教師；安全層用學生', '全部用學生', '實車 0.75 m 內：教師 +14%、學生 +79%；延遲 50 對 15–21 ms（紀錄 016、089）', '地圖要準、安全層要快'],
  ['深度尺度', '不校正', '地板校正', '實車 2–6 m 地板校正後高估 +145%～+167%（紀錄 089）', '校正讓遠處變差'],
  ['特徵比對', 'ORB＋PnP', 'DISK＋LightGlue', '模擬 200 組：成功 99% 對 100%；誤差 2.9 對 4.2 mm；28 對 59 ms（紀錄 010）', '成功率相近、ORB 快一倍'],
  ['行為模仿', 'bc_v2', 'bc_v3、bc_v4', '換一天的畫面平衡準確率 bc_v2 0.491、bc_v3 0.530（紀錄 083）', '新版提升有限且未實車行駛'],
], [0.9, 1.2, 1.1, 2.5, 1.3]));
c.push(P('定位比較另補上 OpenVINS '+cite('openvins')+' 原文使用的 RPE。'+tabRef()+'的數字由紀錄 006 的同一批 9 次模擬（outputs/reports/slam_compare_20261023_183459.csv）重新整理，只平均成功的次數。'));
c.push(TC('定位：OpenVINS 與 ORB-SLAM3（模擬 9 次）'));
c.push(T(['方法', '成功', 'ATE 平均（範圍）', 'RPE／1 m 平均（範圍）', '可用比例', '每張影像處理時間中位'], [
  ['OpenVINS（採用）', '8 / 9', '0.244 m（0.145–0.339）', '0.098 m（0.040–0.127）', '1.00', '27.9–28.2 ms'],
  ['ORB-SLAM3 即時位姿', '6 / 9', '0.243 m（0.101–0.368）', '0.174 m（0.069–0.275）', '0.49', '22.7–24.4 ms（5 次有紀錄）'],
  ['ORB-SLAM3 最終軌跡', '6 / 9', '0.255 m（0.092–0.415）', '0.085 m（0.065–0.123）', '0.50', '—'],
], [1.5, 0.6, 1.4, 1.4, 0.8, 1.3]));
c.push(P('ORB-SLAM3 的 RPE 只在有位姿輸出的時段計算；「最終軌跡」是結束後再最佳化的結果，導航時拿不到。ATE 相近時，OpenVINS 的即時 RPE 比 ORB-SLAM3 即時位姿小。'));
c.push(...F('5_charts/01_sim_openvins_vs_orbslam3.png', '模擬：OpenVINS 與 ORB-SLAM3 的 ATE 與有定位輸出的時間比例'));
c.push(...F('10_process/D_定位速度與誤差.png', '單目、雙目、輪速編碼器在強／弱運動激勵下的誤差（模擬，紀錄 058；橫軸每張影像處理時間，縱軸誤差，對數刻度）'));
c.push(...F('5_charts/08_real_depth_error.png', '實車貼紙量距（11 張貼紙、732 個樣本）：各距離區間的估計誤差中位數（紀錄 089）'));

c.push(H2('各模組處理時間'));
c.push(P(tabRef()+'整理各紀錄中量到的處理時間。測試資料與條件不同，只能看量級，不能直接相加成整體延遲；實車的傳輸延遲見 2.5 節。'));
c.push(TC('各模組處理時間'));
c.push(T(['模組', '每次處理時間', '條件', '紀錄'], [
  ['OpenVINS（每張影像）', '中位 27.9–28.2 ms', '模擬 8 次成功的執行', '006'],
  ['ORB-SLAM3（每張影像）', '中位 22.7–24.4 ms', '模擬，5 次有時間紀錄', '006'],
  ['DA3 Metric Large（每張）', '約 50 ms', '模擬影像，RTX 3090', '016'],
  ['學生深度模型（每張）', '15–21 ms', '模擬影像，3 個種子', '016'],
  ['學生深度＋ResNet18 行為模仿', '17.9＋4.7 ≈ 23 ms（中位）', '本機 GPU', '073'],
  ['ORB＋PnP（每組關鍵幀）', '28 ms', '模擬 200 組', '010'],
  ['DISK＋LightGlue（每組關鍵幀）', '59 ms', '同上', '010'],
  ['實車 DA3 深度節點', '約 4.8 Hz（前一張算完才取下一張）', '12-16 錄影 nav1216d', '2.5 節'],
], [2, 1.8, 1.8, 0.7]));
c.push(H2('迴環修正前後比較'));
c.push(P('12-02 實車錄影：修正前第二圈和第一圈錯開，車子走過的格子有 21.7% 被畫成障礙；修正後降到 5.4%（紀錄 080、081）。12-08 建圖修正後，終點與起點的距離由 0.36 m 修到 0.04 m（系統估計）。'));
c.push(...F('2_mapping/real_1202_map_before_vs_after.png', '12-02 實車：迴環修正前（左）與修正後（右）', 520));
c.push(...F('2_mapping/1216_地圖校正四版本.png', '12-16 第二次建圖的四個版本：不修正、迴環修正、迴環修正＋清除走過的路（離線重建）', 560));
c.push(P('12-16 第二次建圖（243 個關鍵幀、約 53 m）以 2247 筆紀錄離線重建：走過的位置落在障礙格的比例，不修正 4.6%、迴環修正 1.6%；再清除走過的路為 0%，這是做法本身決定的，不代表地圖較準。'));
c.push(H3('與掃描平面圖比較'));
c.push(P('比照 Ren 等人 '+cite('ren')+' 以理想地圖評估地圖的做法，把 12-17 的地圖（map_1217_1701_scan_1217_192029）與 3.2.1 節的掃描平面圖比較（tools/eval_map_vs_scan.py）。掃描中高度 0.08–1.8 m 有東西的格子當作障礙，與建圖程式的障礙高度相同；車身高度以下（0.08–0.3 m）有東西的格子另算一次。兩張圖以旋轉、縮放與平移對齊，分數為兩者障礙與空地重合的格數；比較時容許 1 格（0.05 m）。'));
c.push(...F('12_env/map_vs_scan_overlay.png', '12-17 地圖對齊掃描平面圖後的疊圖'));
c.push(TC('地圖與掃描平面圖比較（12-17 地圖，容許 1 格）'));
c.push(T(['指標', '定義', '對齊時縮放地圖', '不縮放（相信地圖尺度）'], [
  ['障礙 precision', '地圖障礙格中，掃描也是障礙的比例', '0.907', '0.786'],
  ['障礙 recall', '掃描障礙的邊界格（鄰接空地、在地圖範圍內）中，地圖有標障礙的比例', '0.549', '0.377'],
  ['空地 precision（車身高度）', '地圖空地格中，掃描在 0.08–0.3 m 沒有東西的比例', '0.874', '0.843'],
  ['空地 precision（0.08–1.8 m）', '同上，但以 0.08–1.8 m 判斷（桌面也算）', '0.614', '0.552'],
  ['空地 recall', '掃描空地格中（在地圖範圍內），地圖也標空地的比例', '0.898', '0.889'],
  ['落在掃描範圍外', '地圖已知格中，掃描沒有資料的比例', '0.023', '0.113'],
], [1.5, 2.9, 1, 1.1]));
c.push(P('對齊分數在地圖縮放 0.8875 倍時最高（0.80–1.20 每 0.01 搜尋；0.80–1.10 之間分數由 0.89 往兩側遞減）；另兩張地圖（map_1217_1741、map_1217_1701_scan_1217_202547）也落在 0.88–0.89。也就是地圖比掃描大約 13%。掃描的尺度沒有核對，所以還不能判斷是地圖（VIO 尺度）偏大還是掃描偏小；只要用捲尺量一段牆長就能分辨。'));
c.push(P('數字只代表這張地圖與這次掃描；掃描日期與 12-17 建圖不同，期間家具若移動也會算成誤差。Ren 等人 '+cite('ren')+' 的 precision 與 recall 是以規劃路徑是否碰撞計算，定義不同，數字不能直接比較。'));
c.push(H2('完成的地圖、自動建圖與自主導航'));
c.push(P('12-17 沿左牆自動建圖：約 135 s、走 20.5 m 後回到出發點附近自己停車，停車處離出發點 0.49 m；和左側障礙的距離中位 0.33 m（目標 0.35 m，從地圖算）。'));
c.push(...F('2_mapping/1217_沿左牆路線.png', '12-17 沿左牆自動建圖的行駛路線（藍：軌跡；紅點：停車處）', 320));
c.push(P('12-16 自主導航：載入地圖並開機定位後，送出 4 個目標到達 3 個；回出發點時系統估計差 0.06 m，實量差 0.15 m、車頭偏約 90°。'));
c.push(...F('3_trajectory/real_nav_1216.png', '12-16 實車自主導航的系統估計軌跡（nav1216、nav1216d）'));

c.push(H2('開機定位逐次紀錄'));
c.push(TC('實車開機定位'));
c.push(T(['日期', '輪次', '結果', '耗時／備註', '紀錄'], [
  ['12-14', 'iPhone 14 Plus 首次', '成功', '354 s', '123'],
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
  ['12-17', '只用一致視角版本', '成功', '55 s', '151'],
], [0.7, 1.5, 0.6, 2.6, 1.1]));
c.push(P('12-16 的 nav1216b、c 兩輪用錯鏡頭而中止，不列入。合計 12 次成功 7 次（58%）。'));
c.push(H2('自主導航逐次紀錄'));
c.push(TC('實車導航目標'));
c.push(T(['日期', '目標', '結果', '說明', '紀錄'], [
  ['12-14', '(1.47, 2.96)', '中止', '約 20 s 後 VIO 被判失效', '123'],
  ['12-16', '目標 1 (1.47, 2.96)', '到達', '約 42 s，系統估計差 0.07 m', '128'],
  ['12-16', '目標 2 (2.43, −0.26)', '到達', '約 19 s，系統估計差 0.07 m', '128'],
  ['12-16', '回出發點 (0, 0)', '到達', '系統估計差 0.06 m；**實量差 0.15 m、車頭偏約 90°**', '128'],
  ['12-16', '目標 3 (6.3, 0.17)', '中止', '出發 2–3 s，VIO 速度與指令不符', '128'],
  ['12-16', '新地圖 (7.12, 1.02)', '中止', 'VIO 速度與指令不符', '130'],
  ['12-16', '新地圖 (6.63, −0.29)', '中止', '原因沒有查', '130'],
], [0.7, 1.6, 0.6, 2.8, 0.6]));
c.push(P('合計 7 個目標到達 3 個（43%）。12-17 以除錯為主，送出的目標沒有逐一記錄，不列入。'));
c.push(H2('測試總表'));
c.push(TC('測試總次數、成功與失敗'));
c.push(T(['測試', '條件', '總次數', '成功', '未成功', '成功率'], [
  ['模擬自主導航', '7 輪、4 個地圖包、3 個出發點', '28 個目標', '28', '0（碰撞 0）', '100%'],
  ['模擬開機定位', '同上', '7', '7', '0', '100%'],
  ['實車開機定位', '12-14～12-17', '12', '7', '5', '58%'],
  ['實車自主導航', '12-14～12-16', '7 個目標', '3', '4（3 次 VIO 失效、1 次未查）', '43%'],
  ['實車自動駕駛建圖', '12-17', '3', '2', '1（VIO 失效）', '67%'],
], [1.3, 1.9, 0.9, 0.6, 1.7, 0.7]));
c.push(H2('失敗分析'));
c.push(P('只寫紀錄中實際觀察到的現象；原因尚未證實者列為待驗證的假設。'));
c.push(TC('失敗案例'));
c.push(T(['現象', '實際觀察', '可能原因（待驗證）'], [
  ['導航中 VIO 被判失效', '500 個前進中的 2 s 視窗：地板里程車速 / 指令 = 1.73，VIO / 地板里程 = 1.08；失效當下 VIO 比地板里程高 1.3–2.5 倍（紀錄 131）', '車子實際比指令快，使容許差距縮小；VIO 本身也偏高。兩者各占多少沒有區分'],
  ['開機定位被深度核對擋下', 'nav1216e–g 的錨點都在出發點附近，但判「存疑」；離線分析 112/133 張的單張定位與錨點差 < 0.3 m、10°（紀錄 129）', '地圖過舊或規則過嚴；放寬會讓模擬中認錯的案例通過，所以沒有放寬'],
  ['鏡頭斷線後位置發散', 'nav1216e、f 途中鏡頭斷線，之後只剩 IMU，位置飄到 60 m 以上', '斷線原因沒有查明'],
  ['窄處 VIO 失效', '失效前約 3 s 在窄處原地轉（只確認先後順序）', '已改為避開窄於 0.7 m 處，尚未實車驗證'],
  ['補掃撞上椅子底座', '底座低於防撞的高度門檻', '門檻已降低；一次測試在 0.15 m 停車，未確認是否碰到'],
], [1.3, 2.7, 2]));
c.push(H2('展示影片'));
c.push(TODO('（請補：展示影片的檔名或連結、錄製日期與輪次。）'));
c.push(P('建議順序：測試環境 → 建圖 → 在網頁地圖上點目的地 → 行駛到達。若只剪成功片段，字幕應註明總次數與成功率（見 3.10 節）。'));

// ---------- 4 ----------
c.push(H1('建議與結論'));
c.push(H2('限制與改善建議'));
c.push(B('實車沒有外部定位真值；實量只有回出發點一次。'));
c.push(B('實車樣本數少：導航 7 個目標、開機定位 12 次、深度量距一個房間。'));
c.push(B('定位、特徵比對與深度的比較多數只在模擬做過。'));
c.push(B('學生模型模擬較好、實車近處較差，以及單目等速發散的原因，都沒有實驗證實。'));
c.push(B('實驗室尺寸只有 Polycam 掃描與組員估計（約 6 × 7 m），兩者的長邊相差 17–20%，都沒有以捲尺核對；地圖與掃描相差約 13%，原因未定（3.2.1、3.6 節）。'));
c.push(B('地圖與掃描平面圖的比較只做了一張地圖、一次掃描（3.6 節）；障礙 recall 0.549，掃描中的障礙邊界約一半沒有出現在地圖上。'));
c.push(B('實車導航沒有固定條件的重複試驗。MonoNav '+cite('mononav')+' 在多個環境重複跑並記錄撞擊次數；本專題 7 個目標的起點與地圖都不同。'));
c.push(H2('結論'));
c.push(P('本專題讓一台沒有光達、沒有深度相機、也沒有輪速編碼器的差速小車，只靠車上一支手機的單目相機與一顆 MPU6050 IMU，完成室內建圖、載入地圖後的開機定位，以及在地圖上指定目的地後的自主導航。車上只負責感測與驅動馬達，所有模型都在一台有 GPU 的電腦上執行，兩者以 WiFi 連線。'));
c.push(P('這樣的硬體帶來四類問題：單目看不出尺度、單目沒有深度、誤差隨距離累積、無線傳輸有延遲。本專題分別以開源的 OpenVINS 視覺慣性里程計、單目公尺深度模型 DA3、自行實作的 ORB 特徵＋PnP 外觀迴環與位姿圖修正，以及安全監控節點因應，並以 Nav2 規劃路線。另以知識蒸餾訓練較快的學生深度模型，與 ResNet18 行為模仿組成「只看畫面自動駕駛」的模式。'));
c.push(P('實車上，迴環修正把車子走過卻被畫成障礙的格子比例由 21.7% 降到 5.4%；開機定位有效的 12 次中成功 7 次；有紀錄的 7 個導航目標到達 3 個；模擬 28 個目標全部到達。主要的不穩定來源是實車導航中 VIO 被判失效。'));
c.push(TC('目標完成程度'));
c.push(T(['目標', '完成程度', '依據'], [
  ['只用手機建出室內地圖', '完成', '實車多次建圖並完成迴環修正；12-17 沿左牆自動繞行 20.5 m 後自己停下'],
  ['單目＋IMU 得到公尺尺度位置', '部分完成', '模擬全程有位置、ATE 約 0.24 m；實車導航中 VIO 失效是主要中止原因'],
  ['載入地圖後自己認出位置', '部分完成', '12 次成功 7 次，耗時 55–459 s 不等'],
  ['指定目的地自主導航', '部分完成', '模擬 28/28 到達；實車 7 個目標到達 3 個'],
  ['行駛中不撞障礙', '部分完成', '模擬碰撞 0；實車自動行駛撞 2 次，修改後各只再測 1 次'],
  ['每個環節比較後再選型', '完成', '定位、深度、特徵比對、行為模仿都有同資料的對照實驗'],
], [1.6, 0.9, 3.5]));
c.push(P('完整流程（建圖 → 存圖 → 開機定位 → 點目標導航）已在實車上跑通，但穩定性不足以視為可靠的自主導航；實車次數少、沒有定位真值，以上結果只代表這些測試條件。'));
// ---------- 5 ----------
c.push(H1('未來發展方向'));
c.push(P('依優先順序列出：'));
c.push(N('**降低導航中的 VIO 失效**：先收集已標記「真發散／誤判」的資料，再決定改 VIO 或改判斷方式。', 'num2'));
c.push(N('**同場地多次重測並實量**：同起點、同目標重複導航，以捲尺量測停車位置。', 'num2'));
c.push(N('**開機定位的穩定性**：同一張地圖、同一起點重複測試，比較核對規則與學習式特徵在實車的差異。', 'num2'));
c.push(N('**深度模型重新比較**：保留不參與訓練的實車錄影，重新比較教師與學生模型。', 'num2'));
c.push(N('**自動建圖方式比較**：手動、沿左牆、加找未掃描區域各做多次，記錄覆蓋面積與 VIO 失效次數。', 'num2'));

// ---------- 6 ----------
c.push(H1('時間進度表（甘特圖 Gantt Chart）'));
const G = JSON.parse(fs.readFileSync(path.join(__dirname, 'gantt.json'), 'utf8'));
c.push(P('原訂計畫（docs/PLAN.md，紀錄 002）只列出六個階段與各自的通過條件，沒有排定日期，所以下表只有實際進度。'));
c.push(P(`實際進度依 docs/updates 每份更新紀錄的日期與標題關鍵字統計（11_report/make_gantt.py）：格內數字是該週的紀錄筆數，塗色表示該週有進行。一筆紀錄可能同時算入多個項目；${G.n_records} 筆紀錄中有 ${G.n_unmatched} 筆沒有對到任何項目，沒有列入。`));
c.push(TC('實際進度（每週更新紀錄筆數）'));
c.push(GT(G, [
  '完成（001–004）',
  '選定 OpenVINS（006、056–058）',
  '地圖用 DA3、安全層用學生模型（016、089）',
  '外觀迴環與位姿圖修正（080–082）',
  '模擬 28/28；實車 7 個到達 3（115、128、130）',
  '實車 12 次成功 7（123–151）',
  '換 iPhone 14 Plus（122）',
  '沿左牆自動建圖（164–166）',
  '網頁一鍵流程（134、135）',
  '期末報告與簡報（172 起）',
]));
c.push(P('W1 為 10/19 起的一週，依此類推；11/09–11/15（W4）沒有更新紀錄。', { run: { size: 20 } }));
c.push(TODO('（請補：若有學期初的預估進度，可加一列「原先預估」對照。）'));

// ---------- 7 ----------
c.push(H1('參考資料'));
refOrder.forEach((key, i) => {
  const parts = REF[key].split(/(\*[^*]+\*)/).filter(x => x);
  c.push(new Paragraph({ children: [new TextRun({ text: `[${i + 1}] `, font: FONT, size: 20 }),
    ...parts.map(p => p.startsWith('*') ? new TextRun({ text: p.slice(1, -1), italics: true, font: FONT, size: 20 }) : new TextRun({ text: p, font: FONT, size: 20 }))],
    spacing: { after: 80 }, indent: { left: 440, hanging: 440 } }));
});
if (refOrder.length !== Object.keys(REF).length) throw new Error('未在文中引用：' + Object.keys(REF).filter(k => !refOrder.includes(k)).join(','));
c.push(P(`註：${cite('disk')}、${cite('eigen')} 沒有取得原文，書目取自會議論文集網頁；其餘依原文 PDF 核對。DA3 Metric Large 是 ${cite('da3')} 團隊在 Hugging Face 發布的權重，ICLR 論文本文沒有描述 Metric 版本。`, { run: { size: 20, color: '6B7585' } }));

// ---------- 8 ----------
c.push(H1('工作分配'));
c.push(TC('兩學期組員工作分配表'));
c.push(T(['組員', '上學期分工', '本學期分工', '可檢視的成果（程式檔或紀錄編號）'], [
  ['高翊峰', '（請補）', '（請補）', '（請補）'],
  ['蘇峰玄', '（請補）', '（請補）', '（請補）'],
  ['許育銘', '（請補）', '（請補）', '（請補）'],
  ['全組', '（請補）', '（請補）', '—'],
], [1, 2, 2, 2]));
c.push(TODO('（請補：每位成員兩學期負責的模組與成果。）'));
// ---------- 9 ----------
c.push(H1('經費表'));
c.push(P('本專題沒有保存採購紀錄，下表的單價與金額需由組員補上。軟體全部使用開源程式（1.5 節）；運算使用實驗室共用的 RTX 3090 電腦。'));
c.push(TC('專題經費表'));
c.push(T(['項目', '數量', '單價（元）', '金額（元）', '備註'], [
  ['iPhone 14 Plus（車上相機）', '1', '（請補）', '（請補）', '（請補：新購或組員自有）'],
  ['ESP32 開發板', '1', '（請補）', '（請補）', '讀 IMU、輸出馬達 PWM'],
  ['MPU6050 IMU', '1', '（請補）', '（請補）', '—'],
  ['L298N 馬達驅動板', '1', '（請補）', '（請補）', '—'],
  ['TT 直流減速馬達', '（請補）', '（請補）', '（請補）', '—'],
  ['18650 電池', '2', '（請補）', '（請補）', '馬達電源（紀錄 123）'],
  ['行動電源', '1', '（請補）', '（請補）', 'ESP32 電源（紀錄 123）'],
  ['車架、輪子、線材', '（請補）', '（請補）', '（請補）', '—'],
  ['電腦（RTX 3090）', '1', '—', '0', '實驗室共用設備'],
  ['軟體（ROS 2、OpenVINS、Nav2、PyTorch 等）', '—', '0', '0', '開源程式'],
  ['合計', '', '', '（請補）', ''],
], [2.4, 0.8, 1, 1, 2]));

{ const exp=['piggy','mononav','ren','openvins','orbslam3','nav2','da3','dav2','resnet','imagenet','disk','lightglue','orb','eigen','hinton']; if (JSON.stringify(refOrder)!==JSON.stringify(exp)) throw new Error('ref order changed: '+refOrder.join(',')); }
const numCfg = (ref) => ({ reference: ref, levels: [{ level: 0, format: LevelFormat.DECIMAL, text: '%1.', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 440, hanging: 360 } } } }] });
const doc = new Document({
  creator: '高翊峰、蘇峰玄、許育銘', title: '單目視覺慣性里程計之室內建圖與自主導航系統',
  styles: {
    default: { document: { run: { font: FONT, size: 24 } } },
    paragraphStyles: [
      { id: 'Heading1', name: 'Heading 1', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { font: FONT, size: 32, bold: true, color: '000000' }, paragraph: { spacing: { before: 240, after: 240 }, keepNext: true, outlineLevel: 0 } },
      { id: 'Heading2', name: 'Heading 2', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { font: FONT, size: 28, bold: true, color: '000000' }, paragraph: { spacing: { before: 280, after: 120 }, keepNext: true, outlineLevel: 1 } },
      { id: 'Heading3', name: 'Heading 3', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { font: FONT, size: 24, bold: true, color: '000000' }, paragraph: { spacing: { before: 200, after: 80 }, keepNext: true, outlineLevel: 2 } },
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
Packer.toBuffer(doc).then(b => { fs.writeFileSync(OUT, b); console.log('ok', OUT, figN, 'figs', tabN, 'tables', chap, 'chapters'); });
