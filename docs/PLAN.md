# 開發計劃

最後更新：2026-10-23（第 2 次修訂：依階段 2、3 實驗結果調整通過條件，見更新紀錄 006）

## 最終目標

手機相機 + IMU 裝在差速小車上，訓練機遠端運算：

1. 即時估計車子在公尺尺度下的位置（SLAM / VIO）。
2. 一邊走一邊建出可導航的地圖。
3. 操作者在 RViz 地圖上點目標，車子自動規劃路線、避開障礙物並到達。

先在 Gazebo 完成並量化，再接實體硬體。

## 總覽

| 階段 | 目標 | 主要產出 | 通過條件 |
| --- | --- | --- | --- |
| 1 | 模擬資料收集 | 錄影腳本、資料收集駕駛、真值軌跡匯出 | 錄到完整兩圈；IMU 靜止噪聲與設定相符 |
| 2 | SLAM 比較與選定 | OpenVINS、ORB-SLAM3 跑同一份資料的比較報告 | 選定主線：可用比例 ≥ 0.95、即時；ATE ≤ 0.30 m（約 40 m 路線）。已完成：選定 OpenVINS |
| 3 | 建圖 | SLAM 位姿 + 深度 → occupancy grid | 誤標可通行 ≤ 2%、occupied 召回率 ≥ 0.80（容許 1 格） |
| 4 | 導航 | Nav2 閉環：RViz 點目標 → 到達 | 5 個目標來回、0 碰撞、終點誤差 ≤ 0.20 m |
| 5 | 故障注入 | IMU 時間偏移、抖動、掉幀、延遲的影響曲線 | 得出硬體同步精度需求；決定手機 IMU 或 MPU6050 |
| 6 | 實機 | 手機串流、ESP32 IMU 與馬達韌體、校正、試車 | 有人監督下完成短程點對點導航 |

數字門檻是初版目標，第 2 階段跑出基準後可能調整，調整時要在更新紀錄寫明理由。

---

## 階段 1：模擬資料收集

已完成：場景產生器（紋理、MPU6050 噪聲、loop / random 版面）。

待辦：

1. **ROS 橋接設定** `sim/config/bridge.yaml`
   - 橋接 `/clock`、`/cmd_vel`、`/camera/image_raw`、`/camera/camera_info`、`/imu/data`、
     `/camera/depth/image_raw`（只給評估）、`/sim/truth_odom`（只給評估）。
   - 不橋接輪式里程計。
2. **資料收集駕駛** `sim/collect_driver.py`
   - 沿 loop 走廊繞兩圈（第二圈讓 SLAM 有機會回環），用真值位姿追蹤路線。真值只用來開車，不錄進 SLAM 的輸入。
   - 速度在 0.10–0.30 m/s 之間週期變化，並安排幾次停車和原地轉。
     地面車等速直線時 VIO 尺度不可觀，需要加減速激勵。
   - 開頭靜止 5 秒，讓 SLAM 初始化 IMU 重力方向與 bias。
3. **錄影腳本** `scripts/record_sim.sh`
   - 產生場景 → 啟動 Gazebo（headless 算圖）→ 橋接 → robot_state_publisher → 檢查話題 → 錄影 → 駕駛 → 收尾。
   - rosbag2 用 MCAP + zstd 壓縮。估計單次約 1–2 GB；腳本開始前檢查硬碟剩餘空間。
   - 開始前檢查 GPU 沒有被其他人的程式佔用。
4. **工具**
   - `tools/check_topics.py`：確認各話題頻率與內容正常。
   - `tools/export_truth.py`：從 bag 匯出真值軌跡（TUM 格式），供 evo 評估。
   - `tools/imu_static_check.py`：用開頭靜止段估 IMU 噪聲與 bias，確認 Gazebo 確實套用了設定。

通過條件：

- seed 42 錄到完整兩圈，相機 ≥ 19 Hz、IMU ≥ 195 Hz，無長時間斷訊。
- IMU 靜止段的標準差與設定值相差在 20% 以內。

## 階段 2：SLAM 比較與選定

### 候選

| 候選 | 執行方式 | 備註 |
| --- | --- | --- |
| OpenVINS | ROS 2 節點，在 pixi 環境內用 colcon 編譯 | 可即時估計相機與 IMU 的時間差和外參 |
| ORB-SLAM3（單目 + IMU） | 先把 bag 轉成 EuRoC 格式離線跑；選定後再包成 ROS 2 節點 | 有回環與地圖存讀；在 Ubuntu 24.04 編譯可能要修相容性 |

原始碼放在 `third_party/`（不進 git），編譯步驟寫成腳本並記錄 commit 版本。

### 評估

- 工具：evo。
- 指標：ATE（SE(3) 對齊，因為 VIO 應該已有公尺尺度）、Sim(3) 對齊得到的尺度誤差、RPE、跟丟次數與時間、
  每幀處理時間（是否即時）、CPU / GPU 用量。
- `tools/eval_slam.py` 統一輸出 JSON 與圖。

### 測試矩陣

| 變因 | 選項 |
| --- | --- |
| IMU 位置 | chassis（MPU6050）、phone（手機內建） |
| IMU 頻率 | 200 Hz、60 Hz（模擬手機網頁的上限） |
| 紋理 | 有、無（對照） |
| 場景 | seed 42、7、123 |

### 決策

選 ATE 最低、且三個 seed 都不跟丟、能即時處理的那個當主線。另一個保留為對照組，寫進最後的比較章節。

## 階段 3：建圖

1. 用 SLAM 位姿發布 `map → odom → base_link` TF。
2. 深度來源比較：
   - Gazebo 真值深度：上限基準，只用於評估，不用於部署。
   - 單目深度模型 + SLAM 位姿多幀融合：部署方案。
   - SLAM 本身的稀疏特徵點：最低基準。
3. 融合成 occupancy grid（光線投射：沿射線標 free，終點標 occupied），發布 `/map`。
4. `tools/eval_occupancy.py`：由場景 `.json` 的障礙物尺寸畫出真值地圖，計算 IoU、occupied 的 precision / recall。

通過條件：部署方案的「誤標可通行」≤ 2%、occupied 召回率 ≥ 0.80（容許 1 格），且車子實際走過的區域沒有被標成 occupied。

> 修訂說明：原本用逐格 IoU，但真值地圖把障礙物內部與牆厚都算 occupied，相機只看得到表面，
> 連「真值位姿 + 真值深度」都只有 0.17，指標本身不合理。改用安全性（誤標可通行）與容許 1 格的召回率。

## 階段 4：導航

1. Nav2 設定：
   - 全域規劃：Smac Planner 2D 或 NavFn。
   - 控制器：Regulated Pure Pursuit 或 MPPI（差速車）。
   - Costmap：靜態層用第 3 階段的地圖，障礙物層用即時深度點雲。
   - Collision Monitor：前方太近就停。
2. 在 RViz 用「2D Goal Pose」點目標。
3. `tools/eval_navigation.py`：用真值與障礙物尺寸計算碰撞、最小間距、終點誤差、花費時間。
4. 使用 `random` 版面測試。

通過條件：seed 42 上 5 個目標來回，0 碰撞，每個終點誤差 ≤ 0.20 m。

## 階段 5：故障注入

在 Gazebo 和 SLAM 之間插入 `tools/fault_injector.py`，分別測試：

| 故障 | 範圍 |
| --- | --- |
| IMU 與相機時間偏移 | 0、5、10、20、50 ms |
| 時間戳抖動 | σ = 0、2、5、10 ms |
| 掉幀 | 0%、5%、20% |
| 影像延遲 | 50、100、200 ms |

產出：每種故障下 ATE 與跟丟次數的曲線。

用途：

- 判斷實機的時間同步要做到多準。
- 若 MPU6050 走 WiFi 造成的時間誤差落在系統撐不住的範圍，就改用手機內建 IMU。

## 階段 6：實機

1. **手機串流**（不用寫 app）
   - 訓練機提供 HTTPS 網頁，手機用 Chrome 打開。
   - 網頁用 `getUserMedia` 取影像、`DeviceMotionEvent` 取 IMU，以同一個時鐘標時間，透過 WebSocket 傳回。
   - 訓練機上的 ROS 2 節點發布 `/camera/image_raw` 與 `/imu/data`。
2. **ESP32 + MPU6050**
   - 韌體以 200 Hz 讀取 IMU（I²C 400 kHz），每筆附 ESP32 的時間戳，用 UDP 批次傳送。
   - 和訓練機做時鐘同步（類似 NTP 的往返量測）。
3. **ESP32 馬達控制**
   - 透過 UDP 接收 `cmd_vel`。
   - Watchdog：超過 300 ms 沒收到指令就停車。
   - 實體急停開關。
   - WiFi 帳密不寫死在韌體裡（舊韌體有這個問題）。
4. **校正**
   - 手機相機內參：棋盤格。
   - 相機與 IMU 外參和時間差：Kalibr（用 Docker 跑）或 OpenVINS 線上校正。
5. **試車**（有人監督）
   - 先架空車輪測方向，再低速直線，最後短程點對點導航。

---

## 跨階段

- 每次更新照 `CLAUDE.md` 的規則：中文 commit、`docs/updates/` 完整紀錄、`CHANGELOG.md`、推上 GitHub。
- 跑 GPU 工作前先用 `nvidia-smi` 確認，不影響同機其他人的工作。
- 每次錄影和評估都存成 JSON，報告裡的數字一定能追溯到原始檔案。

## 風險

| 風險 | 影響 | 對策 |
| --- | --- | --- |
| ORB-SLAM3 在 Ubuntu 24.04 編譯失敗 | 少一個候選 | 先用 OpenVINS 往下走；或改用 Docker 編譯 |
| 地面車 VIO 尺度不可觀 | 尺度漂移 | 駕駛加入加減速；必要時加入平面運動約束 |
| GPU 被其他人佔用 | 無法錄影或跑深度模型 | 先做不需要 GPU 的工作；錄影排在空閒時段 |
| 硬碟空間（剩約 270 GB） | 錄影塞滿 | 壓縮錄影、單次大小上限、腳本先檢查空間 |
| 手機網頁 IMU 只有約 60 Hz | VIO 精度下降 | 第 2 階段先在模擬測 60 Hz 的影響 |
| WiFi 延遲與時間同步 | 實機 VIO 失效 | 第 5 階段量出容忍範圍，再決定硬體方案 |
