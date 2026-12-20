# 操作情境與判斷條件（依實際程式整理）

本文件只寫程式裡實際存在的流程與數字，每項都附檔案與行號。行號與參數預設值於 2026-12-21 對照 `main`（3fc3928）逐項核對過；
沒有在程式裡確認到的事一律不寫。「有沒有實測過」分開寫在第 7 節，不要和「程式有這個功能」混為一談。

名詞：「實車」＝ 手機＋ESP32＋MPU6050 小車，由 `scripts/run_real.sh` 啟動；「模擬」＝ Gazebo 版（`scripts/run_nav_sim.sh`），流程相同，參數預設不同處會標明。

## 0. 一次運作的整體順序

```
啟動頁（hw/launcher.py）選模式
 ├─ new  建新地圖：感測就緒 → VIO 初始化 → 建圖圈（遙控，或網頁按「開始自動駕駛」沿左牆）→ 迴環修正 → 確認地圖（可補掃）→ 存圖 → 點選目標導航
 ├─ load 載入舊地圖：感測就緒 → VIO 初始化 → 開機定位（找錨點）→ 點選目標導航（也可補掃，補掃結果另存一份）
 └─ auto 看畫面自動駕駛：只錄影，不建地圖、沒有 VIO / Nav2（hw/launcher.py:67-68）
任何時候：vio_guard 檢查定位與感測資料 → 異常則停車；VIO 失效則重啟 OpenVINS 並重新錨定（第 5、6 節）
```

階段名稱（寫在 `$RUN/phase`，網頁據此顯示）：`starting`（run_real.sh:216）→ `mapping`（:239）→ `loop_closing`（:256）→ `exploring`（:364，補掃時）／`review`（:390、:396）→ `nav_starting`（:291）→ `navigating`（:405）；載入地圖的路徑為 `boot_localizing`（:272）→ `nav_starting` → `navigating_loaded`（:413、:418）。

## 1. 啟動與初始化

| 步驟 | 程式實際做的事 | 出處 |
| --- | --- | --- |
| 選模式 | 啟動頁把模式轉成 `run_real.sh` 的環境變數：共通為 `STOP_FRONT_M=0.15`、`FLOOR=1`（地板視覺里程開）、`TOPIC_TIMEOUT=900`、`APP_FLOW=1`、`REAL_DOMAIN_ID=70`；new 加 `MAP_SAVE`、`RUN_NAME=new_<名>`、`AUTO=1`；load 加 `MAP_LOAD`、`RUN_NAME=nav_<名>`、`MAP_SCAN_SAVE`；auto 加 `RECORD_ONLY=1`、`AUTO=1` | `hw/launcher.py:62, 67-82` |
| 地圖名稱檢查 | 只允許英文、數字、底線、減號，最多 40 字；同名地圖（已有 `map.npz`）就拒絕；load 時名稱必須在現有地圖清單內 | `hw/launcher.py:32, 70-73, 78-79` |
| 車子設定 | `hw/car.yaml` 轉成 `car.json` / `car.urdf`（車身尺寸、IMU 位置與軸向、相機內參檔） | `scripts/run_real.sh:82` |
| 感測串流 | `hw/esp32_bridge.py`（IMU、馬達指令）、`phone/phone_bridge.py`（手機影像，預設連接埠 8443）；手機用 Chrome 開 `phone.log` 裡印出的 https 網址 | `scripts/run_real.sh:110-121` |
| 就緒檢查 | `tools/check_topics.py --real --min-camera-hz 10`，最多等 `TOPIC_TIMEOUT` 秒；結果寫 `topic_check.json` | `scripts/run_real.sh:122-123` |
| 核心節點 | OpenVINS（在 `while true` 迴圈裡，結束 1 s 後自動重啟）、地板視覺里程、`slam_tf_bridge`、深度節點、`live_mapper`、`relocalizer`、`vio_guard`、`ros2 bag record` | `scripts/run_real.sh:162-233` |
| VIO 初始化 | 提示「車子靜止 2 秒讓 VIO 初始化」，之後才開始建圖圈 | `scripts/run_real.sh:242` |
| 起步寬限 | `startup_grace_s = 20`：節點啟動後 20 s 內只開「VIO 比指令快」偵測（VIO 第一筆輸出後 `mismatch_grace_s = 3` s 起），「VIO 比指令慢」、輸出中斷等其他偵測等 20 s 後才開 | `nav/vio_guard.py:540-541, 219-228` |
| 起步位移檢查 | 程式預設 `startup_gap_m = 0.5`；**實車腳本預設設成 99.0（等於停用）** | `nav/vio_guard.py:542`、`scripts/run_real.sh:225` |

## 2. 建新地圖

| 步驟 | 條件／動作 | 出處 |
| --- | --- | --- |
| 建圖圈行駛 | 人工遙控（`hw/teleop_web.py` 或 `hw/teleop_key.py`，指令發 `/cmd_vel_teleop`，**必須經過 vio_guard**；腳本提示不要加 `--topic /cmd_vel`，那會繞過 vio_guard），或網頁按「開始自動駕駛」：`drive/auto_drive.py`，實車腳本預設 `follow_wall=left`（沿左牆、牆距 0.35 m、速度 0.15 m/s、可併入往未知區域；沿牆時 `max_run_s = 0` 不限時，其他模式 30 s） | `scripts/run_real.sh:127-136, 243-244`、`drive/auto_drive.py:101` |
| 沿牆繞一圈自動停 | `LapDetector` 偵測到繞回來就停車（`gate.done`，要關掉再開才會重新計時） | `drive/auto_drive.py:174-178` |
| 結束建圖圈 | 網頁按「建圖圈完成」（`app_command` 出現 `finish_lap`）或終端機按 Enter | `scripts/run_real.sh:251-255`、`hw/nav_dashboard.py:11, 30` |
| 迴環修正 | 呼叫 `/relocalizer/close_loop`，`tools/wait_loop_closed.py` 最多等 20 s。回到起點的迴環量測要 3 次一致；沒回到起點時 `loop_fallback_s = 6` s 後改用途中的外觀迴環（`loop_min_gap_m = 3.0`：走過距離差 3 m 以上才算迴環） | `scripts/run_real.sh:258-261`、`nav/relocalizer.py:639, 645` |
| 重建地圖 | 迴環成功（`loop_closure.json` 有 `"center"`）後等 `mapper.log` 出現「重建地圖」（最多 120 s），再往下 | `scripts/run_real.sh:261-266` |
| 凍結與定位 | 呼叫 `/relocalizer/localize true`、`/live_mapper/freeze true` | `scripts/run_real.sh:268-269` |
| 確認地圖（網頁流程 `APP_FLOW=1`） | 階段 `review`：按「自動補掃」可多次（`nav/explore.py`：只走已知空地、到視點原地慢轉一圈；預設最多 4 個視點、300 s、轉速 0.25 rad/s）；按「完成地圖」（`confirm_map`）才往下 | `scripts/run_real.sh:362-371, 387-401` |
| 存圖 | `MAP_SAVE` 目錄存地圖包：`map.npz`（柵格地圖）與 `keyframes.pkl`（關鍵幀） | `scripts/run_real.sh:35, 203, 213` |

## 3. 載入地圖後的開機定位

| 步驟 | 條件／動作 | 出處 |
| --- | --- | --- |
| 載入檢查 | `MAP_LOAD` 目錄必須有 `keyframes.pkl` 與 `map.npz`，缺一就中止 | `scripts/run_real.sh:55` |
| 進入開機定位 | VIO 第一筆輸出後 2 s，`vio_guard` 走一次 `trigger("載入地圖包：開機定位", restart=False)`：停車、**不重啟 OpenVINS**，等 `relocalizer` 全域比對地圖包 | `nav/vio_guard.py:890-895`、`scripts/run_real.sh:225` |
| 手動協助 | 實車 `recovery_motion=manual`：VIO 回來後遙控限速 `manual_max_v = 0.12` m/s、`manual_max_w = 0.5` rad/s，慢慢開到建圖時走過的地方 | `nav/vio_guard.py:561-562, 824` |
| 自動認位置 | 網頁按「自動認位置」：每轉 1.5 s（0.4 rad/s）停 4 s 讓 relocalizer 看畫面，最多 150 s；時間到、手動接手、按停車都會停止（這些秒數與角速度程式裡註明沒有量測依據） | `hw/teleop_web.py:77-99, 246, 259, 326-328` |
| 接受錨點的條件 | 多視角錨點；深度核對結果為「無法判斷」且建議修正量 ≥ `scan_doubt_m = 0.35` m 時**先不接受**；搜尋範圍內最好的比對比例 < `scan_reject_ratio = 0.35` 算「不符」 | `nav/relocalizer.py:505, 517, 603-605` |
| 完成 | `reloc.log` 出現「發布新錨點」；耗時（牆鐘秒）寫入 `boot_localize.json` 的 `boot_anchor_wall_s`；`BOOT_TIMEOUT_S`（預設 0 = 不限）逾時則寫 `null` 並結束 | `scripts/run_real.sh:278-286`、`nav/relocalizer.py:1260` |
| 開機 20 s 沒 VIO | `boot_no_vio_s = 20`：實車（manual）只提示「畫面可能沒有紋理，請把車慢慢轉向有東西的方向後停住」；模擬（scan）才自動原地掃描 | `nav/vio_guard.py:556, 878-889` |

## 4. 指定目標與自主導航

| 步驟 | 條件／動作 | 出處 |
| --- | --- | --- |
| 啟動 Nav2 | 階段 `nav_starting`；`bt_navigator` 進入 active 才算就緒（`ros2 lifecycle get`），沒就緒就重試，最多 `NAV2_TRIES`（預設 3）次，仍失敗則警告「導航目標不會動」 | `scripts/run_real.sh:338-351` |
| 送目標 | 遙控網頁的地圖上點選，或 RViz 的 2D Goal Pose；`nav/goal_marker.py` 轉成 Nav2 目標並寫 `goals_log.json` | `scripts/run_real.sh:405-407`、`nav/goal_marker.py:1-20` |
| 目標檢查 | 目標落在 global costmap 障礙或膨脹核心（≥ 99）時，移到 0.6 m 內最近、成本 < 90 的格子；附近沒有就不送並說明 | `nav/goal_marker.py:13-15` |
| 規劃 | NavFn；`allow_unknown: false`（不穿越建圖時沒看過的區域）；`ALLOW_UNKNOWN=1` 才改成 true | `nav/config/nav2_params.yaml:7, 207`、`scripts/run_real.sh:300` |
| 到達判定 | `xy_goal_tolerance = 0.1` m；`yaw_goal_tolerance = 6.28`（不要求終點朝向） | `nav/config/nav2_params.yaml:42-43` |
| 追蹤 | Regulated Pure Pursuit：目標速度 0.18 m/s、前視 0.35–0.9 m、轉彎半徑 < 0.9 m 時降速；控制頻率 20 Hz | `nav/config/nav2_params.yaml:26, 46-57` |
| 代價地圖 | 解析度 0.05 m、膨脹半徑 0.6 m；實車障礙物最低高度 `OBST_MIN_H` 預設 0.01 m（設定檔原值 0.08，實車啟動時以 sed 取代） | `nav/config/nav2_params.yaml:129, 154, 166, 195`、`scripts/run_real.sh:306-308` |
| Collision Monitor | 前進停止區改為車頭（footprint 最前端）外 `STOP_FRONT_M` = 0.15 m | `scripts/run_real.sh:326-331`、`hw/launcher.py:62` |
| 指令鏈 | `/cmd_vel_nav` →（速度激勵）→ `/cmd_vel_exc` → Collision Monitor → `/cmd_vel_safe` → **vio_guard** → `/cmd_vel` → ESP32 橋接（`cmd_rate_hz = 20`）→ ESP32 | `nav/vio_guard.py:3`、`hw/esp32_bridge.py:316` |
| 速度激勵 | 倍率 `1 + amplitude × sin(2πt/period)`，`amplitude = 0.5`、`period_s = 2.0`（即 0.5–1.5 倍）；`min_output = 0.10` | `nav/excitation.py:22-23, 47-53` |
| 目標重送 | 失敗發生在 VIO 恢復期間：恢復後重送一次；VIO 正常時規劃中止：2 s 後重送一次；使用者按停車、推搖桿或按自動認位置時，記著的重送丟掉 | `nav/goal_marker.py:80-110, 150, 188-191` |

## 5. 異常停車（只停車、不重啟定位）

| 觸發條件 | 動作 | 出處 |
| --- | --- | --- |
| 任一輸入（影像、IMU 等）超過 `stale_s = 1.0` s 沒更新 | `InputHold`：停車等待、**不重啟 VIO**，log「感測器資料停住（多半是無線網路）：停車等待，不重啟 VIO」。資料回來後再等 `grace_s = 3` s 才恢復判斷；停超過 `max_s = 30` s 就不再等，回到原本的「VIO 輸出中斷」判定。`grace_s`、`max_s` 程式註明是起始值、沒有量測依據 | `nav/vio_guard.py:158-190, 866-874` |
| VIO 估計速度遠低於指令（`SlowVioDetector` 成立），且另一個速度來源（`/wheel/odom`＝地板視覺里程）1.5 s 平均 < `still_mps = 0.02` m/s | 判定「卡住」：停車 `stall_hold_s = 2.0` s，不重啟 OpenVINS（`StallCheck`）。另一個來源資料太舊（> 0.5 s）或太少（< 5 筆）時不判斷，照舊當成 VIO 失效 | `nav/vio_guard.py:136-155, 590, 924-935` |
| 導航中目標進行中、連續 `wedge_stuck_s = 10` s 位置幾乎沒動 | `WedgeEscape`：沿剛開過來的路倒退（或前進）`wedge_backup_m = 0.15` m 脫困；前後都有障礙物就不動 | `nav/vio_guard.py:365-415, 582-583, 959-970` |
| 遙控網頁 0.5 s 收不到新指令或網頁斷線 | 遙控端送 0（`deadman_s = 0.5`）；自動駕駛 `enable_timeout_s = 0.5` s 沒收到 enable 也停 | `hw/teleop_web.py:56-72, 421`、`drive/auto_drive.py:7-9, 72` |
| ESP32 超過 300 ms 沒收到指令 | 韌體自行停車（`WATCHDOG_MS = 300`）。韌體另有 `estop_active()`，但 `ESTOP_PIN = -1`，**硬體急停腳位沒有啟用** | `firmware/esp32_car/esp32_car.ino:36-37, 40, 352` |
| 使用者在網頁按停車 | 立即送零速度；補掃中另取消 Nav2 目標並結束探索（只取消目標的話探索會接著送下一個） | `hw/teleop_web.py:257-262`、`scripts/run_real.sh:372-380` |

## 6. 定位失效偵測與恢復（vio_guard）

偵測條件（任一成立即判定 VIO 失效並進入恢復；`nav/vio_guard.py`）：

| 偵測 | 條件 | 參數與出處 |
| --- | --- | --- |
| 速度不符（VIO 比指令快） | 1.5 s 視窗內「VIO 速度平均 − 指令 \|vx\| 平均」> 0.15 m/s；視窗涵蓋 ≥ 0.8 × 1.5 s、VIO ≥ 10 筆、指令 ≥ 3 筆 | `window_s = 1.5`、`margin_mps = 0.15`（:534-535）；`SpeedMismatchDetector`（:60-93）。log「VIO 速度與指令不符」 |
| 尺度塌縮（VIO 比指令慢） | 4 s 視窗內指令平均 ≥ 0.06 m/s，而 VIO 平均 < 0.6 × 指令平均（指令 ≥ 10 筆；只取指令仍在進來的那段） | `SlowVioDetector`（:96-133） |
| 輸出中斷 | `/slam/odom` 超過 `stale_s = 1.0` s 沒有新輸出 | :919-921。log「VIO 輸出中斷」 |
| 恢復中漂移 | 恢復期間車子只停著或原地轉，新 VIO 位置卻漂超過 `recover_drift_m = 0.3` m | :576、:830。log「恢復中車子沒有平移，新的 VIO 位置卻漂了…」 |
| 起步位移差 | 建圖圈起步時 VIO 位移與指令積分差過大；程式預設 0.5 m，**實車腳本設為 99（停用）** | :542、`run_real.sh:225` |
| 恢復逾時 | 恢復中 `recover_timeout_s = 120` s 沒重新錨定，再重啟一次 OpenVINS | :546 |
| 靜止漂移（不判失效） | 車子確定靜止、VIO 卻估出 > `still_drift_mps = 0.03` m/s：只啟用 OpenVINS 的靜止提示（`/ov_msckf/stationary_hint`）直到下次非零指令 | :545、:458-471 |

恢復流程（檔頭說明 `nav/vio_guard.py:11-17`；`recovery_motion` 程式預設 `scan`〔:559〕，**實車腳本預設 `manual`**〔`run_real.sh:207, 223`〕）：

1. 指令歸零、發布 `/vio_guard/reset`；manual 時 log「recovery_motion=manual：停車等 VIO 重新初始化，期間不接受遙控、請不要碰車」（:984-985）。
2. 結束目前的 OpenVINS（外層迴圈 1 s 後重啟；車子靜止時由 ZUPT 初始化）。
3. `slam_tf_bridge` 收到 reset 後重新算高度修正並等待重新錨定；`relocalizer` 進入全域模式求絕對位姿；`live_mapper` 與 `relocalizer` 丟掉失效前 `rollback_s` 秒的地圖資料與關鍵幀（:9、:14-15）。
4. 新 VIO 開始輸出後 log「VIO 已回來：恢復遙控（限速 0.12 m/s、0.5 rad/s），請慢慢開回走過的地方讓它重新錨定」（:824）；模擬（scan）則改自動原地掃描（每轉約 30° 停 `scan_pause_s`，最多一圈）。
5. 收到 `/slam/anchored` 後 log「已重新錨定，清除 global costmap，恢復導航」（:804），恢復輸出並由 `goal_marker.py` 重送當時失敗的目標；120 s 沒錨定就從 1. 重來。

## 7. 與報告表（系統運作情境的現況）的對照

「程式依據」欄是本文件第 1–6 節核對的結果；「實車證據」欄指本資料夾能找到的原始紀錄，沒有就寫沒有。

| 報告情境 | 本文件章節 | 程式依據 | 實車證據（本資料夾） |
| --- | --- | --- | --- |
| 啟動與初始化 | 1 | 有 | 具備啟動與 guard 日誌的場次可回查 `topic_check.json`、`vio_guard.log`；索引見 [real_robot_demo](real_robot_demo/README.md) |
| 建立新地圖 | 2 | 有 | 有（`new_map_*`、`map1216` 等 run）；12-19 有地圖對 Polycam 場地掃描的對齊比較，見 [實驗結果](experiment_results/README.md) |
| 載入地圖與開機定位 | 3 | 有 | 有耗時紀錄 `boot_localize.json`；[定位 CSV](real_robot_demo/boot_localize_by_run.csv) 只含可解析的錨定時間；單日成功／失敗與母數依該日實驗紀錄 |
| 點選目標導航 | 4 | 有 | 有 Nav2 log 與 `goals_log.json`；統計見 [real_robot_demo/real_nav_goals_by_run.csv](real_robot_demo/real_nav_goals_by_run.csv) |
| 定位失效與恢復 | 6 | 有 | 有失效與恢復的原始 log 與逐事件分析（[failure_analysis](failure_analysis/README.md)）；沒有統計成功率 |
| 異常停車 | 5 | 有 | **沒有專門測試**。實車資料中 log 出現過「感測器資料停住」停車事件（次數見 failure_analysis），但沒有刻意製造斷線的對照測試 |
