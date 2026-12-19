# 專題報告素材

從 `outputs/` 與 `docs/report/figures/` 複製、截圖而來，原始檔沒有改動。
「建議章節」可依你的目錄調整。數字出自 `docs/updates/` 的紀錄（括號內為編號）。

另有 [模型參考資料.md](模型參考資料.md)（模型、授權與書目）和 [其他可用資料.md](其他可用資料.md)（還沒收進來的素材）、[同類論文圖表對照.md](同類論文圖表對照.md)。模型之間的比較見 [模型比較.md](模型比較.md)。

實車測試的文字整理：[12-16](實車測試_2026-12-16.md)、[12-17](實車測試_2026-12-17.md)。
台科大版型的專題報告簡報（20 頁，附備忘稿）：`9_slides/專題報告.pptx`（`tools/make_ntust_deck.py`）。（請補）欄位要自己填。

講稿：`講稿_專題簡報.md`（搭配網頁簡報：主簡報 23 頁＋附錄 7 頁；逐頁講稿、模型講解、問答準備）。
書面報告：`11_report/專題書面報告.docx`（37 頁，台科大電機系實務專題成果報告格式，由 `11_report/build_report.js` 產生；甘特圖資料由 `11_report/make_gantt.py` 從更新紀錄統計）；交件檢查清單：`期末交件檢查清單.md`。

流程解析圖（`10_process/`，`tools/plot_process_figs.py`）：A 建圖流程時間軸、B 地圖與車上畫面對照（含迴環前後放大）、C 各模式運作矩陣、D 定位方法速度與誤差。

實測環境與時序（`12_env/`）：`lab_map_obstacles.png` 實驗室地圖與手動框的障礙區 O1–O4、面積估計（`make_lab_map.py`）；`lab_scan_topview.png` Polycam 掃描的實驗室俯視圖、`map_vs_scan_overlay.png` 12-17 地圖對齊掃描的疊圖（`make_lab_scan_fig.py`；掃描資料由 `tools/lab_scan_plan.py`、`tools/eval_map_vs_scan.py` 產生，PLY 放在 outputs/lab_scan/ 不進 git）；`timing_sequence.png` 各資料流的時序圖（`make_timing.py`，數字由 `measure_latency.py` 從 12-16 nav1216d 的 bag 量出）。

實車照片（`13_car/`）：`car_overview.jpg` 左前方全車、`car_esp32_mpu.jpg` 正前方 ESP32 與 MPU6050 近照，框出 L298N、ESP32、MPU6050（`make_car_photo_fig.py`；原始照片 12.jpg、13.jpg 不進 git，輸出不帶 EXIF）。

圖庫（`14_gallery/`）：更新紀錄裡出現過的實車照片、車上畫面與 2D 地圖的總索引（[14_gallery/README.md](14_gallery/README.md)）；30 張地圖（實車 26、模擬 4）用同一畫法重畫成單張與總表（`make_gallery.py`）。

`6_more/launcher_page.png`：啟動頁截圖，IP 欄位已遮蔽。

`2_mapping/1217_沿左牆路線.png`：12-17 沿左牆自動建圖的軌跡（建議章節：實車建圖）。

## 1_real：實車畫面

都是車上手機看到的畫面。挑的是沒有拍到人臉的。

| 檔名 | 內容 | 來自 | 建議章節 |
| --- | --- | --- | --- |
| real_1120_boxes.jpg | 實驗室地面與收納箱 | 11-20 錄影 `space_s1b`（iPhone 11） | 實驗環境 |
| real_1202_boxes.jpg | 同一區收納箱 | 12-02 錄影 `calib1202` | 實驗環境 |
| real_1208_apriltag_near.jpg | 近距離的量距貼紙 | 12-08 錄影 `tags1208rec`（089） | 深度估計的評估方法 |
| real_1208_apriltag_far.jpg | 遠處有兩張量距貼紙 | 同上 | 深度估計的評估方法 |
| real_1214_iphone14_chairs_tag.jpg | 椅子腳與貼紙 | 12-14 錄影 `room1214`（123） | 實驗環境、換手機 |
| real_1214_iphone14_checkerboard.jpg | 收納箱、地上膠帶、遠處棋盤格 | 同上 | 實驗環境 |
| real_1214_iphone14_boxes_tag.jpg | 工作台下的收納箱與貼紙 | 同上 | 實驗環境 |
| calib_iphone14_checkerboard.png | 相機校正時拍的棋盤格（有拿板子的手和鞋） | iPhone 14 Plus 校正（122）。這批紙不平，參數是暫定值 | 相機校正 |
| policy_replay_agree.jpg | 模仿開車：綠箭頭是人、紅箭頭是模型，兩者一致 | 11-20 錄影的離線重播（073） | 模仿學習 |
| policy_replay_disagree.jpg | 同上，兩者不一致 | 同上 | 模仿學習、限制 |

模仿學習兩張的畫面標有 `[train]`，是訓練用過的資料，只能當示意，不能當測試成績。
畫面左上角的文字有重疊，是原影片就有的。

## 2_mapping：建圖結果

白色是可以走、黑色是障礙、灰色是沒看過；紅線是車子軌跡。

| 檔名 | 內容 | 來自 | 建議章節 |
| --- | --- | --- | --- |
| real_1202_map_before_vs_after.png | **迴環修正前（左）後（右）**。開過的格子被畫成障礙：21.7% → 5.4% | 12-02 錄影離線重跑，080 對 081 | 建圖與迴環 |
| real_1208_map_before_loop.png | 迴環修正前（深度取 1.5 m 內） | 12-08 實車 `full090`（091） | 建圖與迴環 |
| real_1208_map_after_loop.png | 迴環修正後，同一次 | 同上 | 建圖與迴環 |
| real_1208_map_old_depth_setting.png | 舊的深度設定：障礙 31.5 m²、可走 12.0 m² | `tags1208rec` 離線重建 `D_da3_vio`（089） | 深度估計 |
| real_1208_map_new_depth_setting.png | 新的深度設定：障礙 13.4 m²、可走 24.7 m² | 同上 `E_default089`（089） | 深度估計 |
| sim_map_depth_gt.png | 模擬：用模擬器的正確距離建圖 | seed 42，位姿用 SLAM 估的（017） | 深度估計對地圖的影響 |
| sim_map_depth_da3.png | 模擬：用 DA3 估的距離 | 同上 | 同上 |
| sim_map_depth_student.png | 模擬：用學生模型估的距離 | 同上 | 同上 |

- 12-08 兩張修正前後的差別用看的不明顯；要展示修正效果請用 12-02 那張。
- 12-02 那張的百分比是 081 紀錄的數字，不是圖上標的。
- 模擬三張標題上的 IoU、known、false-free 是 10-24 當時的設定，不代表現在的版本。

## 3_trajectory：軌跡比較

黑線是模擬的真實路線，紅線和藍虛線是估計路線（兩種對齊方式）。

| 檔名 | 內容 | 來自 | 建議章節 |
| --- | --- | --- | --- |
| sim_traj_openvins.png | OpenVINS，ATE 0.207 m | `seed42_chassis_imu200_smooth_strong`（10-23） | 定位方法比較 |
| sim_traj_orbslam3.png | ORB-SLAM3 即時輸出，ATE 0.323 m | 同一段錄影 | 定位方法比較 |

只是單一錄影。整體比較請用 `5_charts/01`。

| 檔名 | 內容 | 來自 | 建議章節 |
| --- | --- | --- | --- |
| real_nav_1216.png | 實車 4 個目標：地圖上的估計軌跡、目標、中止位置 | 12-16 `nav1216`、`nav1216d`（128），[tools/plot_real_nav.py](../tools/plot_real_nav.py)（153） | 實車結果 |

real_failures.png（155，[tools/plot_failure_cases.py](../tools/plot_failure_cases.py)）是四種實車失敗：導航中止、相機斷線後位置發散、無線停頓、開機定位慢或沒通過。建議放在限制與問題分析。

軌跡是系統自己估的位置，沒有真值；回出發點那次實量差 15 cm、車頭偏約 90°（128）。

## 4_sim_screens：模擬畫面

| 檔名 | 內容 | 來自 | 建議章節 |
| --- | --- | --- | --- |
| rviz_goal_t020 / t060 / t110.jpg | RViz：建圖與導航的不同時間點 | 影片 `s33_一般目標_4倍速.mp4` 的第 20、60、110 秒 | 系統展示、自動導航 |
| rviz_gap_t040 / t135.jpg | RViz：穿縫路線 | 影片 `s33_穿縫路線_6倍速.mp4` 的第 40、135 秒 | 自動導航 |
| sim_robot_camera.png | 模擬車上相機看到的畫面（Gazebo 產生） | `seed42_chassis_imu200_smooth` 錄影 | 模擬環境 |

兩支影片是 10-27 的檔案，對應哪一次執行沒有留紀錄，請只當畫面示意，不要引用成績。

## 5_charts：已畫好的圖表

和 `docs/report/figures/` 相同的 10 張。每張的說明、條件與限制見 [docs/report/README.md](../docs/report/README.md)。

| 編號 | 建議章節 |
| --- | --- |
| 01–03 | 定位方法比較、穩健性測試 |
| 04–05 | 自動導航（模擬） |
| 06–07 | 建圖與迴環 |
| 08 | 深度估計 |
| 09 | 換手機、重新定位 |
| 10 | 限制與問題分析 |

`11_real_coverage.png`（168，[tools/coverage_curve.py](../tools/coverage_curve.py)）：實車兩輪建圖看過的面積對時間、路徑長。各 1 次、起點與停止條件不同、距離與面積是系統估計，**不能當作兩種做法的優劣結論**。建議章節：實車建圖。

## 6_more：補拍的圖

| 檔名 | 內容 | 來自 | 建議章節 |
| --- | --- | --- | --- |
| sim_gazebo_seed42_top.png | 模擬場地俯視（8 個障礙物、紋理牆面與地板） | Gazebo seed 42 視窗截圖（130） | 模擬環境 |
| sim_gazebo_seed42_oblique.png | 同一場地斜視 | 同上 | 模擬環境 |
| real_1214_replay_rviz.png | RViz：相機畫面、地圖、局部代價地圖、深度點雲、規劃路線（綠） | 重播 12-14 `nav1214_ip14p` 錄影（131） | 系統展示、自動導航 |
| real_1214_replay_web_dashboard.png | 遙控網頁：定位狀態、地圖與路線、車上畫面、搖桿 | 同上 | 系統展示 |
| real_1208_depth_1.png | 原圖＋彩色深度圖：鐵櫃、貼紙、牆角 | 12-08 錄影 `tags1208rec` 第 127 s，`depth_all.npz` 的 DA3 原始輸出 | 深度估計 |
| real_1208_depth_2.png | 同上：椅子的細金屬腳 | 第 149 s | 深度估計 |
| real_1208_depth_3.png | 同上：收納箱、垃圾桶、辦公椅 | 第 217 s | 深度估計 |

- RViz 和網頁兩張是**重播錄影**時截的：地圖是 12-08 建的，目標是重播當下才送的，車子的移動來自錄影，沒有照畫面上的路線開。只能當介面與規劃的示意，不能寫成導航成功。兩張是不同時刻，車子位置和路線不同。
- 深度圖紅色近、藍紫色遠，色階固定 0–4 m（超過 4 m 用最深色）。深度是存成 160×120 的版本，放大看會有鋸齒。
- 這三張只是展示，沒有真值；準確度請引用 `5_charts/08`。

## 7_diagrams：系統圖

| 檔名 | 內容 | 建議章節 |
| --- | --- | --- |
| system_dataflow.png | 實車系統資料流：手機、ESP32、各 ROS 2 節點、控制指令 | 系統架構 |
| system_slide.png | 簡報用簡化版（16:9）：感測 → 定位 → 建圖 → 導航 → 控制，加安全監控 | 簡報 |
| system_overview_real.png | 放實際畫面的總覽：手機畫面、DA3 深度、地圖與路線、IMU、馬達指令（12-16 同一時刻，154） | 系統架構（放第一張） |
| system_workflow.png | 網頁啟動的操作流程：建新地圖或載入舊地圖 → 導航 | 系統架構、系統展示 |

- 用 [tools/make_system_diagrams.py](../tools/make_system_diagrams.py) 畫，內容依 `run_real.sh`、`launcher.py`、`nav.launch.py`（148）。
- 是網頁啟動的預設組合（地板視覺里程開）。只畫主要連線：relocalizer、live_depth_node 的部分輸入寫在方框裡，沒有另外拉線。
- 看畫面自動駕駛只在建圖圈能用（和只錄影模式）。

## 8_models：模型與狀態圖

| 檔名 | 內容 |
| --- | --- |
| arch_depth.png、arch_policy.png | 深度蒸餾、看畫面自動駕駛的架構圖 |
| train_depth.png、train_policy.png | 兩個模型的訓練結果（`outputs/distill/student_real`、`outputs/policy/bc_v2`、紀錄 016、083） |
| state_flow.png | 操作流程的狀態圖（`run_real.sh`） |
| state_guard.png | 安全監控 `vio_guard` 的狀態圖 |
| state_autopilot.png | 自動駕駛開關的狀態圖（`drive/autopilot.py`） |
| state_explore.png | 自動建圖的行駛邏輯：沿左牆、左轉看、去灰色區域、回出發點（171） |

用 [tools/make_model_diagrams.py](../tools/make_model_diagrams.py) 畫（151）。

## 缺的圖

| 缺什麼 | 怎麼產生 |
| --- | --- |
| 手機網頁畫面（傳相機與 IMU、鏡頭選單） | 啟動 `scripts/run_real.sh` 後手機開網頁，按手機截圖。不用車子動 |
| 實車自動導航成功的畫面或影片 | 目前沒有成功的紀錄可拍，要等車子問題解決後重測 |
