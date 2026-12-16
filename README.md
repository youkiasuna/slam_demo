# SLAM Demo：單目相機 + IMU 的 SLAM 與導航

用一台手機相機加上 IMU（MPU6050 或手機內建 IMU），讓差速小車在室內即時定位、建圖，
並在地圖上點選目標後自動導航。所有運算在訓練機上遠端執行。

開發順序：先在 Gazebo 模擬中完成 SLAM 與導航，再接上實體硬體（手機、ESP32、MPU6050）。

## 架構

```text
手機相機 + IMU（phone/ 網頁串流，或 Gazebo）
   │
   ├─► OpenVINS（單目 + IMU VIO）──► 公尺尺度位姿 ──► slam_tf_bridge ──► TF map → odom → base_link
   │         │ 3D 特徵點                                   ▲
   │         ▼                                             │ 修正 map → odom
   ├─► 單目深度 DA3 ──► 用 VIO 特徵點校正尺度              relocalizer（對建圖圈關鍵幀 ORB + PnP）
   │         │
   │         ▼
   │   live_mapper ──► /map（occupancy grid）、/camera/obstacle_points（即時點雲）
   │                         │
   ▼                         ▼
 RViz 點目標 ──► Nav2（NavFn 規劃 + Regulated Pure Pursuit + 點雲障礙層）
                             │ /cmd_vel_nav
                             ▼
                  （excitation：導航時注入速度激勵，可選）
                             ▼
                  collision monitor（即時點雲緊急煞車）──► /cmd_vel → Gazebo（之後換成 ESP32）
```

原則：

- Gazebo 真值（`/sim/truth_odom`、深度相機）只給評估程式與資料收集用的駕駛，不進入 SLAM 或導航。
- 實車沒有輪速編碼器，所以模擬也不提供輪式里程計給 SLAM / 導航。
- 輸出（場景、錄影、評估結果）一律寫到 `outputs/`，不進 git。報告用的圖、數字和影片另外放在 [docs/report/](docs/report/README.md)。
- 這台機器在模擬階段的瓶頸是 CPU：Gazebo、即時 SLAM、錄影一次只跑一個，否則會掉幀或讓 SLAM 退化。

## 階段

詳細待辦與通過條件見 [docs/PLAN.md](docs/PLAN.md)。

| 階段 | 內容 | 狀態 |
| --- | --- | --- |
| 0 | 專案骨架、pixi 環境 | 完成 |
| 1 | Gazebo 場景：紋理、MPU6050 噪聲 IMU、資料收集路線、錄影 | 完成 |
| 2 | SLAM 比較：ORB-SLAM3 vs OpenVINS（ATE / RPE / 尺度 / 延遲 / 跟丟） | 完成：選定 OpenVINS；雙目（65 mm）離線比較：強激勵 ATE 0.21 → 0.04 m，弱激勵單目 3/3 發散、雙目 0.06–0.12 m（056）；閉環導航 7 種子雙目 28/28、0.2 m 內 27/28、0 接觸（同批單目 26/28、21/28、2 次接觸，057）；後輪霍爾編碼器讓單目弱激勵不再發散（0.34–0.63 m）、閉環 7 種子 0.2 m 內 19 → 23/28（雙目 28/28，058、061）；模擬手機影像（捲簾、模糊、JPEG、延遲）下單目 6/6 發散、修正劣化節點後重跑：單目 + 編碼器強 / 弱激勵 0.11–0.16 / 0.47–2.35 m、雙目 0.07–0.14 / 0.12–0.26 m（061、065、066）；紋理少或無紋理時沒有編碼器的方法（含雙目）都會發散，加編碼器的都不會（059）；手機影像下的閉環導航雙目 12/16、單目 + 編碼器 10/16，都沒有 VIO 失效（066）；編碼器輪徑差 5% 會讓誤差翻倍（063）；逐項拆解重做：單目怕雜訊、雙目怕 JPEG，影響大部分來自 OpenVINS 直方圖等化，關掉後（離線）手機單目強激勵不發散、雙目 0.03–0.06 m、稀疏紋理雙目 + 編碼器 0.04–0.16 m（067）；閉環關掉等化後雙目 14/16、單目 + 編碼器 13/16，手機單目（實車 v1）16/16 到達、0.2 m 內 11/16（068） |
| 3 | 建圖：SLAM 位姿 + 深度 → occupancy grid，與真值比較 | 進行中：DA3 + VIO 尺度校正；蒸餾學生模型（精度勝老師、延遲 1/3） |
| 4 | 導航：RViz 點目標 → Nav2 → 到達，5 個目標來回無碰撞 | 進行中：外圈走廊真值深度 5/5；VIO 失效恢復（靜止提示、原地掃描、多視角重新定位）；房間內部真值深度 seed 42 31/32、0 碰撞；6 個沒測過的場景加 seed 42：b33 28/28、到達點 0.2 m 內 21/28、0 接觸（b27 32/32、17/32；b25 28/32、10/32）；純相機在內部還不行，外圈到達率約 45% |
| 5 | 故障注入：IMU 時間偏移與抖動、掉幀、WiFi 延遲 | 完成：抖動需 ≤ 5 ms；IMU 方案依實機量到的手機抖動決定 |
| 6 | 實機：ESP32 IMU 韌體、手機串流、相機–IMU 校正、監督下試車 | 第一版硬體（手機單目 + ESP32：MPU6050、TT 馬達）的一鍵流程 `scripts/run_real.sh` 完成（只錄影 / 建圖圈 + 導航，空跑通過，060）；後輪霍爾編碼器韌體已接好；實車調參工具（IMU 軸向與雜訊、馬達、相機–IMU 角度與時間差、編碼器、VIO 參數掃描）完成（062）；實車上線（070）：iPhone 11 內參 rms 0.37 px、相機–IMU 角度與時間差、網頁遙控、兩段實車錄影；離線 OpenVINS 在 IMU 雜訊改成開車震動的等級後不再發散（沒有真值）；IMU 停掉時韌體會自己重新初始化（071）；直線 85 cm 來回單目尺度大 35% 且越來越偏（071）；暫不加編碼器，只用畫面 + MPU6050；072：MPU6050 安裝角度補償、實車即時 VIO 原地轉發散（離線加提示 205 → 2.6 m）、行為模仿第一版與單目深度安全層（還不能上車）、ESP32-CAM 韌體（未上機）；073：陀螺儀轉速回授修直線偏移、同一房間示範重訓（驗證 0.817）、看畫面自動行駛節點（遙控網頁開關、深度安全層改逆深度地板校正，離線與不接硬體測過，實車未測）；074：實車監督測試自動駕駛、修 7 個問題（接近距離、可靠傳送、車身中線區塊、卡住脫困、轉一下停一下等）；即時與離線 SLAM 12 組設定 × 3 段全部發散（重新量的鏡頭角度也一樣）；行為模仿換一天的畫面 0.55–0.57（驗證 0.79–0.83）；075：MPU6050 軸向錯 90°（晶片 Y 朝前，改 `y,-x,z`），074 全部發散的一個主要原因；地板視覺里程（公尺尺度、不靠 IMU）當輪速計餵 OpenVINS 後 11-24 三段跑兩次都不發散（離線）；鏡頭仍約 3°（074 的 10.4° 不採用）；076：地板里程 + 陀螺儀平面 EKF（`tools/planar_ekf.py`，離線），B 段回起點和畫面量的差 0.09 m、A 段 280 s 航向差 5.4°；077：EKF 即時節點，`view_vio_live.sh` 預設開地板里程 + EKF（錄影模擬即時不發散），`car.yaml` 加 ZUPT 0.5；078：地板自我校正鏡頭角度工具（合成資料找得回來，11-24 套用後航向變差、不採用；航向上限是陀螺儀比例）；079：手機串流約一半時段一陣一陣到（晚 0.2–0.27 s），網頁加「只送最新」、JPEG 品質選項與診斷回報；080：實車確認 IMU 軸向、重量安裝角度後即時 VIO 三輪（約 30 分鐘）都不發散；EKF 航向改只用陀螺儀（28° → 0.9°）；迴環修正讓地圖車子走過的格子被畫成障礙 17% → 5%（位姿固定時換 DA3 深度只差 1.6 個百分點）；081：外觀迴環（每個關鍵幀比對所有舊關鍵幀、不看 VIO 位置），沒停回起點時用途中的迴環修正，12-02 第 3 輪 18.0% → 3.9%；082：建圖加速，迴環重建 2318 張 31 → 7 s、即時每幀 18 → 3.3 ms，地圖逐格相同；083：行為模仿用 12-02 錄影跨天測試 0.49–0.53，同樣 0.25 m/s 的畫面多一天資料 0.477 → 0.550，`bc_v4` 沒有比 `bc_v3` 好；084：模擬閉環回歸測試（081 + 082）沒有變差，修正重新錨定後第一張深度用到舊錨點（`relocalizer`、`live_mapper` 等 1 s），相對地圖誤差改用地圖實際的位姿；085：057 起的閉環批次沒傳 `SEED`，每一輪都在 seed 42 場景跑別的種子的目標（有的離障礙物 0.08 m），已修正並加檢查；086：正確場景手機單目 4 批到達 108/108、0.2 m 內世界 84、1 輪接觸 0.7 mm，s57 一再接受錯的錨點（最多 2.48 m）、單一門檻擋不乾淨；模擬 `timeout` 加 `-k`；087：多視角錨點深度「無法判斷」且建議修正 ≥ 0.35 m 先不接受，手機單目 14 輪到達 55/56、錯的錨點（> 0.4 m）0/7；122：實車改用 iPhone 14 Plus，內參暫定（紙不平、要重做）、鏡頭角度與時間差重量；123：iPhone 14 Plus 繞房間 VIO 不發散、對 12-08 地圖尺度 0.977，載入地圖包導航因馬達推不動中止，vio_guard 加卡住判斷（實車未測）；124：手機網頁鏡頭選單（廣角 / 超廣角），phone_bridge 檢查鏡頭和內參檔是否對得上；128：實車自動導航 4 個目標到達 3（回出發點實量差 15 cm、車頭偏約 90°），開機定位三輪沒通過，還不穩定；129–133：iPhone 14 Plus 重建地圖與導航中止分析；134：網頁一鍵流程（`hw/launcher.py`），重播通過、實車未測 |

## 環境

使用 [pixi](https://pixi.sh)，環境裝在專案內的 `.pixi/`，不影響 conda。

| 環境 | 內容 | 用途 |
| --- | --- | --- |
| `default` | ROS 2 Jazzy、Gazebo Harmonic、Nav2、OpenVINS 編譯工具、evo | 模擬、SLAM、導航、評估 |
| `orbslam` | OpenCV 4、Eigen 3.4、Pangolin | ORB-SLAM3（對照組） |
| `depth` | PyTorch（CUDA）、transformers、rclpy | 單目深度模型（DA3、Depth Anything V2） |

```bash
cd /media/ee303/1tb/slam_demo
pixi install                      # 預設環境
pixi run build-openvins           # 下載固定版本的 OpenVINS、套用相容補丁並編譯
pixi run -e orbslam build-orbslam3
pixi install -e depth
pixi run test                     # 單元測試
```

## 常用指令

| 指令 | 用途 |
| --- | --- |
| `pixi run record` | 產生場景 → Gazebo → 資料收集駕駛 → 錄影（含完整性檢查）。環境變數 `SEED`、`IMU_MOUNT`、`IMU_RATE`、`STYLE`、`SPEED`、`RECORD_DEPTH`、`CAMERA_RATE`、`STEREO_BASELINE`（m，> 0 時多錄右相機，056） |
| `pixi run matrix` | 階段 2 測試矩陣：多份錄影 × OpenVINS / ORB-SLAM3，彙整到 `outputs/reports/` |
| `bash scripts/run_openvins.sh <run>` | 對一份錄影跑 OpenVINS 並評估（`OV_SET` 可臨時覆蓋參數；`OV_STEREO=1` 用雙目錄影的左右相機；`OV_DEGRADE=phone` 影像先變成像手機拍的，061；`OV_WHEEL_ARGS` 模擬編碼器的輪徑 / 時間戳 / 打滑誤差，063；`PLAY_START` / `PLAY_DURATION` 只播一段、`OV_HINTS=rot_still` 依錄影的指令重送原地轉 / 靜止提示，074；`OV_FLOOR=1` 地板視覺里程當輪速計、`OV_IMU_YAW=-90` 播放時把 IMU 轉回車身方向（075 之前的實車錄影），075） |
| `pixi run bash scripts/run_stereo_compare.sh` | 單目 vs 雙目 OpenVINS：錄雙目（65 mm、15 Hz），同一份錄影跑單目（左相機）與雙目，強 / 弱激勵各 3 個種子（056） |
| `pixi run bash scripts/run_stereo_nav.sh` | 閉環導航單目 vs 雙目：每個種子依序跑單目、雙目（b59 設定、房間內部目標、7 種子），彙整到 `outputs/nav_bench/`（057）；`MODES` 可加 `mono_wheel`、`stereo_wheel`（058） |
| `pixi run bash scripts/run_wheel_compare.sh` | 單目 / 單目 + 編碼器（霍爾、20 格碼盤）/ 雙目 / 雙目 + 編碼器 OpenVINS 離線比較，強 / 弱激勵各 3 種子（058）；標籤加 `_phone` 用手機影像劣化（061） |
| `bash scripts/run_orbslam3.sh <run>` | 對一份錄影跑 ORB-SLAM3 並評估 |
| `pixi run nav-sim` | 閉環：建圖圈 → Nav2 導航到 5 個目標 → 評估（`RELOC`、`EXCITE`、`GUARD`、`LOOP`、`DEPTH_TOPIC`；`TEST_FAULT_S` / `TEST_MAP_FAULT_S` 在導航 / 建圖圈中強制觸發一次 VIO 失效；`ALLOW_UNKNOWN=1` 可規劃穿過未知區，搭配 `GOALS=nav/config/goals_interior.json` 走房間內部；`FREEZE_MAP` 預設 2（只鎖建圖圈已知的格子），1 全部凍結、0 不凍結；`CORNER_SPIN=1` 建圖圈在角落原地轉一圈；`SCAN_MATCH=2` 深度和建圖圈地圖比對（修正、掃描恢復、確認錨點，1 只記錄）、`EXPLORE=1` 建圖圈後探索房間內部（兩者一起開效果最好，047），`LAP_SCAN=1` 建圖圈中也比對（沒有效果），`LOOP_PG=1` 迴環修正用位姿圖優化（和 `SCAN_MATCH=2` 一起開目前最準，050）、`SCAN_PARTIAL=1` 掃描比對只修可觀分量，都還在驗證、預設關；`SCAN_MATCH=2` 時導航中的柵格圖預設先對準再寫、比對也用對準過的導航層（`MAP_WRITE`、`SCAN_NAV_LAYER`，055）；`STEREO_BASELINE=0.065` OpenVINS 用雙目（057）；`WHEEL=1` 加模擬後輪編碼器（058）；`DEGRADE=phone` 相機影像先變成像手機拍的（063）；`CONTROLLER=mppi`、`STATIC_LAYER=0`、`WARMUP=1` 為實驗選項）。手動中止過模擬後先跑 `scripts/clean_sim_leftovers.sh`（會清掉殘留的 `/clock` 轉發；執行目錄有 `clock_publishers.txt` 表示 `/clock` 不只一個發布者，結果不可採用） |
| `INTERACTIVE=1 VIEW=1 LOOP_PG=1 SCAN_MATCH=2 LOOP=1 RELOC=1 EXCITE=1 ALLOW_UNKNOWN=1 pixi run bash scripts/run_nav_sim.sh` | 互動模式：主機桌面開 Gazebo 和 RViz，車子先自己繞建圖圈；終端出現「互動模式」後，在 Gazebo 的地面上按住左鍵、往車頭方向拖、放開（目標箭頭外掛，第一次會自動編譯），或在 RViz 用 2D Goal Pose，車子自己規劃路線過去、到點後轉到箭頭方向；Ctrl+C 結束（051、053） |
| `pixi run bash scripts/view_sim.sh` | 在主機桌面開 Gazebo 畫面與 RViz，觀看正在跑的閉環模擬 |
| `bash scripts/nav_benchmark.sh` | 同一設定連續跑 N 次閉環並彙整（`REPEATS`、`LABEL`） |
| `pixi run bash depth/distill/prepare.sh`、`depth/distill/train.py` | 單目深度蒸餾：老師標註（模擬錄影名稱或實車 `outputs/real/<run>`，069；實車只取開車段，070）、訓練學生、`eval_student.sh` 在 seed 42 測試；即時節點用 `DEPTH_STUDENT_CKPT` 切換（模擬 + 實車：`outputs/distill/student_real`） |
| `pixi run fault-matrix` | 階段 5：對錄影注入時間偏移、抖動、掉幀、延遲，離線跑 OpenVINS 並彙整 |
| `ESP32_IP=<IP> [RECORD_ONLY=1] pixi run bash scripts/run_real.sh` | 實車（`STOP_FRONT_M` 碰撞監控前進停止區，123）：量測填 `hw/car.yaml` 後一鍵啟動。`RECORD_ONLY=1` 只錄感測器（之後 `run_openvins.sh outputs/real/<run>` 離線看漂移）；完整模式遙控建圖圈（`hw/teleop_key.py`）→ Enter → Nav2，RViz 指定目標。`FAKE_ESP32=1` 可空跑（見 [docs/HARDWARE.md](docs/HARDWARE.md)，060）；組好車後的參數校正見 [docs/TUNING.md](docs/TUNING.md)（062）。遙控：`pixi run env ROS_DOMAIN_ID=70 python hw/teleop_key.py --topic /cmd_vel`，或網頁 `hw/teleop_web.py`（瀏覽器開 `http://<主機 IP>:8445`，070）。完整模式加 `FLOOR=1`：地板里程當輪速計給 OpenVINS、平面 EKF 記錄（077，實車未測） |
| `pixi run bash scripts/view_vio_live.sh outputs/real/<run>` | 實車只錄影模式跑著時，在主機開即時 OpenVINS + RViz（`MAP=1` 預設再加即時深度與柵格建圖，結束時存地圖；不發布 `/cmd_vel`，074；`FLOOR=1` 預設加地板里程當輪速計與平面 EKF，077） |
| `PLAY_START=<秒> PLAY_DURATION=<秒> pixi run bash scripts/offline_map.sh outputs/real/<run> <標籤>` | 實車錄影的一段離線建圖：OpenVINS + 即時深度 + 柵格建圖，存地圖並畫上 VIO 軌跡（074）；`FULL=1` 完整模式建圖 + 迴環修正、`FLOOR=1` 地板里程、`MAP_MAX_RANGE`、`DEPTH=da3` / `DEPTH_CKPT`（080）；`FULL=1` 時播完前 `CLOSE_BEFORE_S`（預設 25）秒呼叫 close_loop、等地圖重建完再存（081） |
| `pixi run python tools/floor_odom.py --bag outputs/real/<run>/bag` | 地板視覺里程計：已知鏡頭高度與俯仰，追蹤地板算車身速度（公尺尺度、不靠 IMU），存 `<run>/floor_odom.csv`；`tools/eval_real_vio.py` 有這個檔就用它當實際車速參考（075） |
| `pixi run python tools/floor_calib.py --bag outputs/real/<run>/bag [--gyro-scale <比例>] [--write hw/car.yaml]` | 只用地板畫面 + 陀螺儀估地板里程的鏡頭 roll / pitch / yaw（直走假轉動、轉彎比例、側向偏差），寫 `camera.floor_rpy_deg`；11-24 套用後航向閉合變差，預設不用（078） |
| `pixi run python tools/planar_ekf.py --run outputs/real/<run> [--est <VIO estimate.tum>]` | 地板里程 + 陀螺儀的平面 EKF：不靠 VIO 的 2D 里程計（零點只在停車時學、門檻丟掉錯的地板轉速），給 `--est` 時和 VIO 比（同時段 2D 對齊的位置差、路程比；076）；`--ros-args -p manifest:=<car.json>` 是即時節點，發 `/floor_ekf/odom`（077） |
| `pixi run python hw/esp32_selftest.py --ip <IP>` | 實機：ESP32 上線自檢（見 [docs/HARDWARE.md](docs/HARDWARE.md)）；`hw/fake_esp32.py` 可在沒有硬體時試跑 |
| `pixi run python tools/calibrate_camera.py` | 實機：棋盤格相機內參校正 |
| `pixi run python hw/esp32_bridge.py` | 實機：ESP32 小車 UDP ↔ ROS（`-p esp32_ip:=...`），韌體見 `firmware/esp32_car/` |
| `pixi run phone` | 手機串流：手機 Chrome 開 `https://<電腦IP>:8443`，影像與 IMU 發布成 ROS 話題 |

### 場景產生器選項

```bash
pixi run python sim/generate_world.py --seed 42 --output outputs/worlds/seed_42
```

| 選項 | 說明 |
| --- | --- |
| `--imu-mount chassis` / `phone` | IMU 裝在車身中央（MPU6050 on ESP32）或與相機同位置（手機內建） |
| `--layout loop` / `random` | `loop` 保留繞牆走廊給資料收集；`random` 障礙物任意擺放 |
| `--no-texture` | 素面牆與地板，作為對照組 |
| `--no-depth` / `--depth-rate` | 不產生真值深度相機 / 真值深度頻率 |

## 目錄

| 目錄 | 內容 |
| --- | --- |
| `sim/` | 場景產生器、橋接設定、資料收集駕駛 |
| `slam/` | OpenVINS 設定模板 |
| `mapping/` | occupancy grid、真值地圖、地圖評估 |
| `nav/` | SLAM → TF 橋接、即時建圖、重新定位、速度激勵、Nav2 設定與行為樹 |
| `depth/` | DA3 / Depth Anything V2 推論、即時深度節點 |
| `phone/` | 手機免 app 串流（網頁 + 訓練機端橋接） |
| `tools/` | 評估、匯出、彙整工具 |
| `scripts/` | 一鍵流程（錄影、SLAM、矩陣、閉環、基準測試、編譯） |
| `patches/` | OpenVINS、ORB-SLAM3 的相容補丁 |

## 更新紀錄

每次更新的完整說明在 [docs/updates/](docs/updates/)，摘要見 [CHANGELOG.md](CHANGELOG.md)。
