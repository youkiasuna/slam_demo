# 系統架構：ROS 2 節點、話題、資料流與技術選擇

資料來源：`scripts/run_real.sh`（實車啟動順序）、各節點原始碼中的 `create_subscription` / `create_publisher` / `create_service`（2026-12-21 對照 `main` 3fc3928 逐檔 grep），
以及 `docs/updates/` 的更新紀錄（記錄當時的選擇理由與測試結果）。程式裡找不到的事不寫。

## 1. 整體資料流（實車）

```
手機 iPhone（Chrome 開網頁，WebSocket / https:8443）
  └─ phone/phone_bridge.py ──► /camera/image_raw、/camera/camera_info、/phone/imu
MPU6050 ─ ESP32（UDP）
  └─ hw/esp32_bridge.py ◄── /cmd_vel（≈20 Hz 換成左右輪 duty）；──► /imu/data、（有編碼器時）/wheel/odom、/wheel/ticks

/camera/image_raw ─► tools/floor_odom.py（地板視覺里程）──► /wheel/odom ─► tools/planar_ekf.py ──► /floor_ekf/odom
/imu/data + /camera/image_raw + /wheel/odom(FLOOR=1) ─► OpenVINS（ov_msckf）──► /ov_msckf/odomimu
/ov_msckf/odomimu ─► nav/slam_tf_bridge.py ──► /slam/odom、TF map→odom→base_link、/slam/anchored、/slam/start_pose
/camera/image_raw ─► depth/live_depth_node.py（DA3 Metric Large；或蒸餾學生）──► /camera/depth_est
/camera/depth_est + /slam/odom ─► nav/live_mapper.py ──► /map、/camera/obstacle_points、/camera/obstacle_points_local
/camera/image_raw + /camera/depth_est + /slam/odom + /map ─► nav/relocalizer.py ──► /reloc/correction、/reloc/anchor、/reloc/loop_closed、/reloc/laps、/reloc/lap_path
                                                                  ▲ 服務 close_loop / localize / restart_mapping

網頁（hw/teleop_web.py + hw/nav_dashboard.py）──► /cmd_vel_teleop、/auto_drive/enable、/app/command、目標 PoseStamped
nav/goal_marker.py ──► Nav2 action navigate_to_pose；nav/explore.py ──► /cmd_vel_nav（補掃時）
Nav2（controller / planner / behavior / bt_navigator / collision_monitor）──► /cmd_vel_nav
/cmd_vel_nav ─► nav/excitation.py ─► /cmd_vel_exc ─► collision_monitor ─► /cmd_vel_safe ─┐
/cmd_vel_teleop（遙控）──────────────────────────────────────────────────────────────────┴► nav/vio_guard.py ──► /cmd_vel ──► esp32_bridge ──► ESP32 馬達
nav/vio_guard.py 另發 /vio_guard/reset、/vio_guard/state、/ov_msckf/rotating_hint、/ov_msckf/stationary_hint
```

模擬版把「手機＋ESP32＋真實相機」換成 Gazebo 的相機、IMU 與（可選的）深度相機，其餘節點相同；GUARD=0 時 `nav/cmd_passthrough.py` 取代 vio_guard（`run_real.sh:228-231`，只用於不要 VIO 監測的測試）。

## 2. 節點清單（實車）

「來源」欄：**開源**＝直接使用現成軟體；**開源＋修改**＝使用開源程式，組內加補丁（`patches/`）；**自行開發**＝組內撰寫。

| 節點／程序 | 檔案（啟動行 `run_real.sh`） | 訂閱（輸入） | 發布（輸出）／服務 | 來源 |
| --- | --- | --- | --- | --- |
| esp32_bridge | `hw/esp32_bridge.py`（:110） | `/cmd_vel`、`/wheel/odom` | `/imu/data`、`/wheel/odom`、`/wheel/ticks` | 自行開發 |
| phone_bridge | `phone/phone_bridge.py`（:116） | 手機網頁 WebSocket | `/camera/image_raw`、`/camera/camera_info`、`/phone/imu` | 自行開發 |
| robot_state_publisher | ROS 2 套件（:120） | `car.urdf`（由 `hw/car.yaml` 轉出） | TF（車身、感測器相對位置） | 開源 |
| OpenVINS | `ov_msckf run_subscribe_msckf`（:162） | `/imu/data`、`/camera/image_raw`、（FLOOR=1）`/wheel/odom`、`/ov_msckf/stationary_hint`、`/ov_msckf/rotating_hint` | `/ov_msckf/odomimu` 等 | 開源＋修改（6 個補丁） |
| floor_odom | `tools/floor_odom.py`（:169） | `/camera/image_raw` | `/wheel/odom`（地板視覺里程，數值是影像推得的速度，不是編碼器） | 自行開發 |
| planar_ekf | `tools/planar_ekf.py`（:170） | `/imu/data`、`/wheel/odom` | `/floor_ekf/odom` | 自行開發（概念參考 quandy2020/autonomy 的 PlanarEkf，Apache-2.0，檔頭註明程式自己重寫） |
| slam_tf_bridge | `nav/slam_tf_bridge.py`（:173） | `/ov_msckf/odomimu`、`/reloc/correction`、`/reloc/anchor`、`/vio_guard/reset` | `/slam/odom`、TF、`/slam/anchored`、`/slam/start_pose` | 自行開發 |
| live_depth_node | `depth/live_depth_node.py`（:184，pixi `depth` 環境） | `/camera/image_raw`、`/camera/camera_info`、VIO 特徵點雲、`/vio_guard/reset` | `/camera/depth_est`、`/camera/depth_est/status` | 節點自行開發；模型為開源 DA3 Metric Large 或自行蒸餾的學生模型 |
| live_mapper | `nav/live_mapper.py`（:198） | `/camera/depth_est`、`/camera/camera_info`、`/slam/anchored`、`/reloc/loop_closed`、`/reloc/correction`、`/vio_guard/reset`；服務 `~/clear`、`~/freeze` | `/map`、`/camera/obstacle_points`、`/camera/obstacle_points_local`、`/reloc/correction` | 自行開發（`mapping/occupancy.py`、`mapping/scan_match.py`） |
| relocalizer | `nav/relocalizer.py`（:206） | `/slam/odom`、`/camera/image_raw`、`/camera/camera_info`、`/camera/depth_est`、`/map`、`/vio_guard/reset` | `/reloc/correction`、`/reloc/anchor`、`/reloc/loop_closed`、`/reloc/laps`、`/reloc/lap_path`；服務 `~/close_loop`、`~/localize`、`~/restart_mapping` | 自行開發（ORB 為 OpenCV；位姿圖在 `nav/posegraph.py`） |
| app_phase | `tools/app_phase.py`（:217） | `/app/command` | `/app/phase` | 自行開發 |
| pose_logger | `tools/pose_logger.py`（:218） | `/slam/odom` | 檔案 `slam_base.tum`、`pose_logger.json` | 自行開發 |
| vio_guard | `nav/vio_guard.py`（:222） | `/cmd_vel_safe`、`/cmd_vel_teleop`、`/slam/odom`、`/slam/anchored`、`/wheel/odom`（stall）、`/imu/data` 與 `/camera/camera_info`（資料新鮮度）、`/navigate_to_pose/_action/status`、`/local_costmap/costmap`、`/vio_guard/nav_started` | `/cmd_vel`、`/vio_guard/reset`、`/vio_guard/state`、`/ov_msckf/rotating_hint`、`/ov_msckf/stationary_hint` | 自行開發 |
| excitation | `nav/excitation.py`（:335，EXCITE=1 預設） | `/cmd_vel_nav` | `/cmd_vel_exc` | 自行開發 |
| Nav2 | `nav/launch/nav.launch.py`（:345）：controller_server（RPP）、planner_server（NavFn）、behavior_server、bt_navigator、collision_monitor；`nav/lifecycle_driver.py` 逐步啟動 | `/camera/obstacle_points*`、`/map`、TF | `/cmd_vel_nav`、`/cmd_vel_safe`（collision monitor 輸出）、`/plan`、costmap | 開源（參數與啟動程式由組內調整，`nav/config/nav2_params.yaml`） |
| explore | `nav/explore.py`（:369） | `/map`、`/local_costmap/costmap`、`/reloc/lap_path` | `/cmd_vel_nav`、Nav2 目標 | 自行開發 |
| goal_marker | `nav/goal_marker.py`（:407） | `/app/command`、`/vio_guard/state`、目標箭頭 PoseStamped、`/global_costmap/costmap` | Nav2 action `navigate_to_pose`、`goals_log.json` | 自行開發 |
| auto_drive | `drive/auto_drive.py`（:130，AUTO=1） | `/camera/image_raw`、`/auto_drive/enable`、`/map` | `/cmd_vel_teleop`（或 RECORD_ONLY 時 `/cmd_vel`）、`/auto_drive/status` | 自行開發；行為模仿模型以 ResNet18（ImageNet 預訓練）微調 |
| teleop_web / nav_dashboard | `hw/teleop_web.py`、`hw/nav_dashboard.py` | `/camera/image_raw`、`/camera/depth_est`、`/auto_drive/status`、`/map`、`/plan`、`/vio_guard/state`、`/app/phase`、`/reloc/laps`、`/slam/start_pose`、costmap、`/collision_monitor_state` | `/cmd_vel_teleop`、`/auto_drive/enable`、`/app/command`、目標 PoseStamped；Nav2 取消目標服務 | 自行開發 |
| launcher | `hw/launcher.py` | 使用者輸入 | 啟動 `run_real.sh` | 自行開發 |
| ESP32 韌體 | `firmware/esp32_car/esp32_car.ino` | UDP 馬達指令 | UDP IMU 封包（含 `stopped_by_watchdog` 等旗標）、馬達 PWM；`WATCHDOG_MS = 300` | 自行開發 |
| rosbag2 | `ros2 bag record -s mcap`（:232） | 見 `BAG_TOPICS`（`run_real.sh:124-125`） | `outputs/real/<run>/bag` | 開源 |

## 3. 主要話題一覽

| 話題 | 型別 | 發布者 → 訂閱者 | 說明 |
| --- | --- | --- | --- |
| `/camera/image_raw` | Image | phone_bridge → OpenVINS、floor_odom、depth、relocalizer、auto_drive、網頁 | 手機影像；約 15 Hz（例：nav1216d 的 `topic_check.json` 為 14.96 Hz；`/imu/data` 199.15 Hz） |
| `/imu/data` | Imu | esp32_bridge → OpenVINS、planar_ekf、vio_guard | MPU6050 |
| `/wheel/odom` | Odometry | floor_odom（FLOOR=1）或 esp32_bridge（有編碼器）→ OpenVINS、planar_ekf、vio_guard（stall） | 實車第一版沒有編碼器，這個話題的數值來自影像 |
| `/slam/odom` | Odometry | slam_tf_bridge → vio_guard、relocalizer、pose_logger | VIO 位姿（odom → base_link，z 固定為地面） |
| `/camera/depth_est` | Image | live_depth_node → live_mapper、relocalizer、網頁 | 單目深度（公尺） |
| `/map` | OccupancyGrid | live_mapper → Nav2、explore、relocalizer、auto_drive、網頁 | 柵格地圖，0.05 m |
| `/camera/obstacle_points`、`…_local` | PointCloud2 | live_mapper → Nav2 障礙層、collision_monitor | 導航用障礙點 |
| `/reloc/correction`、`/reloc/anchor` | PoseStamped | relocalizer / live_mapper → slam_tf_bridge | map → odom 修正與錨點 |
| `/slam/anchored` | Bool | slam_tf_bridge → vio_guard、live_mapper | 重新錨定完成 |
| `/vio_guard/reset`、`/vio_guard/state` | Empty、String | vio_guard → slam_tf_bridge、relocalizer、live_mapper、depth、goal_marker、網頁 | 失效通知與狀態 |
| `/cmd_vel_nav` → `/cmd_vel_exc` → `/cmd_vel_safe` → `/cmd_vel` | Twist | Nav2 → excitation → collision_monitor → vio_guard → esp32_bridge | 指令鏈（見 operational_scenario.md 第 4 節） |
| `/cmd_vel_teleop` | Twist | 遙控網頁、auto_drive → vio_guard | 遙控也必須過 vio_guard |
| `/app/command`、`/app/phase` | String | 網頁 → app_phase、goal_marker；app_phase → 網頁 | 流程按鈕與階段 |
| `/auto_drive/enable`、`/auto_drive/status` | Bool、String | 網頁 ↔ auto_drive | 自動駕駛開關與狀態 |
| `/ov_msckf/stationary_hint`、`/ov_msckf/rotating_hint` | Bool | vio_guard → OpenVINS（補丁後） | 靜止／原地轉提示 |

## 4. 開源／組內修改／自行開發的分界

| 類別 | 項目 | 依據 |
| --- | --- | --- |
| 開源，直接使用 | ROS 2 Jazzy、Gazebo（gz-sim 8）、Nav2（RPP、NavFn、behavior、bt_navigator、collision_monitor）、rosbag2、RViz、OpenCV（ORB、PnP）、PyTorch、evo | `pixi.toml` |
| 開源，組內修改 | **OpenVINS**（`rpng/open_vins`，固定 commit `69488123`）加 6 個補丁：`open_vins_jazzy`（相容）、`open_vins_bias_prior`、`open_vins_rotation_hint`、`open_vins_stationary_hint`、`open_vins_wheel`、`open_vins_zupt_output` | `scripts/build_openvins.sh:9-17`、`patches/` |
| 開源，僅用於比較 | **ORB-SLAM3**（`UZ-SLAMLab/ORB_SLAM3`，固定 commit `4452a3c4`）加 `orb_slam3.patch`，離線跑 EuRoC 格式 | `scripts/build_orbslam3.sh:8-15`、`pixi.toml` 的 `orbslam` 環境 |
| 開源模型 | Depth Anything 3 Metric Large（老師與即時深度）、Depth Anything V2 Small（學生模型的架構，蒸餾目標）、ResNet18 ImageNet 預訓練（行為模仿） | `depth/da3_model.py`、`depth/predict_depth_dav2.py:25`、`drive/train_policy.py:3` |
| 自行開發（組內訓練） | 蒸餾學生模型（`depth/distill/`）、行為模仿模型（`drive/train_policy.py`） | 更新紀錄 016、072–074、083 |
| 自行開發 | 手機網頁串流、ESP32 韌體與橋接、地板視覺里程＋平面 EKF、`slam_tf_bridge`、`live_depth_node`、`live_mapper`、`relocalizer`（多視角錨點、外觀迴環、位姿圖）、`vio_guard`、`excitation`、`explore`、`goal_marker`、`auto_drive` 與沿牆、遙控／導航網頁、啟動頁、評估與繪圖工具 | 上表第 2 節 |

注意事項（查證結果，要如實寫）：

- `depth/da3_model.py:4-5` 與 `:22` 的 DA3 程式碼與權重**讀取舊專案路徑**（`/media/ee303/1tb/lingbot_map/outputs/...`），不在本程式庫內；本資料夾不含任何模型權重。要在另一台機器重現深度相關結果，需要重新取得 DA3 Metric Large 並設定路徑。
- `nav/relocalizer.py` 的外觀迴環概念，更新紀錄 081 寫的是比對 LooperRobotics／tinynav 的做法後自行實作；有沒有逐行取用他人程式沒有做過比對，列為待查（見 [missing_evidence.md](missing_evidence.md)）。
- `phone/certs/`（手機網頁 https 憑證）在工作目錄中，**沒有放進本資料夾**。

## 5. 技術選擇與紀錄中寫的理由

只列更新紀錄裡有實測數字或明文理由的選擇；「理由」欄是紀錄的內容，不是本資料夾新增的判斷。

| 選擇 | 紀錄中的理由與證據 | 出處 |
| --- | --- | --- |
| 用 OpenVINS（單目＋IMU）做 VIO，ORB-SLAM3 當對照 | 模擬 7 份錄影（主場景重複 3 次）：OpenVINS 8/9 成功、ATE 平均 0.244 m、可用比例 1.00；ORB-SLAM3 6/9、0.243 m、可用比例 0.49（最低 0.10）。「兩者精度相近，但 OpenVINS 每次 8 秒內初始化、全程不中斷」。重算見 [experiment_results/vio_comparison](experiment_results/vio_comparison/summary.md)；選取的 9 次是我們反推的（紀錄沒有逐列列出） | 更新紀錄 006 |
| 補丁：靜止提示、原地轉提示、ZUPT 輸出 | 恢復時車子停著，停車 60 s 漂 293 m、有提示時 6 mm（模擬）；原地轉幾乎沒有視差，重啟後的 VIO 常漂 0.3–1 m；原版靜止初始化後一直 ZUPT 不會發布位姿 | `nav/vio_guard.py:19-37`（程式註解，來自更新紀錄 018、019、028、034） |
| 地板視覺里程當輪速計（FLOOR=1） | 實車第一版沒有編碼器（紀錄 070）。紀錄 075：IMU 軸向轉正後，舊錄影 B 段 6 次有 5 次不發散、A 與 C 仍發散；再把地板視覺里程當輪速計餵給 OpenVINS（配對容許 0.12 s），A / B / C 三段 6 次都不發散，VIO／地板路程比中位數 1.00–1.13（離線重跑，不是實車即時結果）。紀錄 089 另記：地板里程比 VIO 短 1.39 倍，原因沒查 | 更新紀錄 070、075–077、089 |
| 單目深度用 DA3 Metric Large，原始公尺深度直接用（`DEPTH_SCALE=raw`） | 12-08 貼紙測距：DA3 原始 ±15%；VIO 特徵點比例中位 0.68 等於把深度縮小約三成；地板校正 2 m 外高估 1.5–3 倍。重算見 [experiment_results/depth_and_distill](experiment_results/depth_and_distill/README.md) | 更新紀錄 089；`run_real.sh:175-183` |
| 深度蒸餾到 Depth-Anything-V2-Small | 目標：閉環中的深度模型更快、更省 GPU，精度不輸老師；訓練不用 Gazebo 真值（實機沒有真值）。模擬 seed 42 測試錄影 1131 張（VIO 尺度校正後）：學生 24.8 M 參數，AbsRel 0.089–0.090，老師 0.095；延遲 15–21 ms，老師 50 ms | 更新紀錄 016 |
| 外觀迴環＋位姿圖修正地圖 | 080 的做法只在車子停回起點後才比對；081 改成每個關鍵幀都找迴環，沒回到起點也能用途中的迴環 | 更新紀錄 050、080、081、082 |
| Nav2 + NavFn + RPP + Collision Monitor | 模擬隨機場景 108/108 到達的閉環測試用的就是這組；MPPI 與無靜態層另試過，紀錄 022 記為負面結果 | 更新紀錄 006、022；重算見 [experiment_results/sim_navigation](experiment_results/sim_navigation/summary.md) |
| `allow_unknown: false` | 規劃不穿越建圖圈沒看過的區域（097；設定檔註解） | `nav/config/nav2_params.yaml:7` |
| 實車遙控與自動駕駛都經過 vio_guard | 094：VIO 失效恢復時只轉發限速遙控，遙控不能繞過 vio_guard | `nav/vio_guard.py:3`、`run_real.sh:243-244` |
| 輪式里程計預設關 | CLAUDE.md 規則：實車第一版沒有編碼器，之後加裝並用同樣錄影／種子比較後再決定是否採用 | `CLAUDE.md`、更新紀錄 058、060 |
| 沿左牆自動建圖 | 使用者要求自動駕駛「像走迷宮一樣，貼著左邊的牆壁或障礙物，保持一定安全距離去行駛」（原因：車體走得太隨機） | 更新紀錄 164 |

沒有紀錄理由的選擇（例如為什麼選 iPhone 而不是其他手機之外的相機）不在此列；程式與紀錄裡有寫的只有「第一版用手機單目、沒有編碼器」這個事實（更新紀錄 070）。
