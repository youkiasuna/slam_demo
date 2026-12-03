# 實機上線步驟

照順序做，每一步都有檢查方法。前一步沒通過不要往下。
第 3 步之後的參數校正（IMU 軸向、馬達、IMU 雜訊、相機–IMU 角度與時間差、編碼器、VIO 參數）見 [TUNING.md](TUNING.md)。

## 0. 量測小車，填 `hw/car.yaml`

第一版硬體：手機單目（網頁串流）+ ESP32（MPU6050 IMU、L298N 驅動 TT 直流馬達）；之後後輪換 TT 霍爾編碼器馬達（見第 7 節）。
量測值都填進 [hw/car.yaml](../hw/car.yaml)，`scripts/run_real.sh` 啟動時用 `hw/make_car_manifest.py` 產生 OpenVINS 設定、URDF、Nav2 車身。

| 項目 | `hw/car.yaml` 的欄位 | 預設（Gazebo 車模） |
| --- | --- | --- |
| 左右輪距（輪胎中心到中心） | `track_width` | 0.20 m |
| base_link 離地高度（兩後輪軸中點正上方、底盤高度） | `base_height` | 0.067 m |
| 後輪半徑 | `wheel_radius` | 0.0325 m |
| 車身外框（含輪子） | `footprint` | 0.42 × 0.32 m |
| 手機後鏡頭相對 base_link 的位置與朝向 | `camera.xyz_in_base`、`camera.rpy_in_base_deg` | (0.18, 0, 0.16)、朝正前方 |
| MPU6050 相對 base_link 的位置、晶片軸向 | `imu.xyz_in_base`、`imu.axes` | (0, 0, 0.08)、`x,y,z` |

手機和 MPU6050 都要**剛性固定**在車上（手機架不能晃）：相機–IMU 外參是固定值，晃動會直接變成 VIO 誤差。

MPU6050 沒和底盤平行時（072）：車子放平地靜止，`pixi run python hw/calib_imu.py tilt --esp32-ip <IP>`，同一位置原地轉 180° 再跑一次加 `--pair <第一次的 JSON> --write`，寫進 `imu.rpy_in_base_deg`（run_real.sh / esp32_bridge 會轉回車身方向；要先關 run_real，同一個埠）。
每次重新夾手機，鏡頭角度會差幾度（072：兩次夾上差約 5°）→ 先錄一段有轉彎的暖身錄影跑 `hw/calib_cam_imu.py --write`。
MPU6050 的軸向（075）：看晶片小板印的 X / Y 箭頭。目前這台 Y 箭頭朝車頭、晶片面朝上 → `imu.axes: "y,-x,z"`（075 之前填 `x,y,z`，錯 90°，
陀螺儀 z 不受影響所以一直沒發現，VIO 因此從起步就估錯尺度）。重新固定 MPU6050 後先跑 TUNING 第 1 步 `hw/calib_imu.py axes` 確認。
`hw/calib_cam_imu.py` 只有原地轉時量不到 yaw，也會把 IMU 晶片本身的傾斜算進鏡頭角度（工具假設 IMU = 車身）：074 量到的鏡頭仰 10.4–11.3° 不採用，
地板投影一致性顯示鏡頭仍是 car.yaml 的約 3°（075）。
地板里程用的鏡頭角度可以只用畫面 + 陀螺儀估（`tools/floor_calib.py`，078）：錄靜止 5 s → 原地左轉整數圈停回同一個畫面 → 右轉同樣圈數 → 直線前進、倒退各 1.5 m 三次（捲尺量）。11-24 套用的結果還不採用，見 078。
實車測試前：iPhone「自動鎖定」設「永不」（鎖定後網頁停止送資料）；比對 phone.log 的 userAgent 確認是校正過內參的那支手機。
手機網頁（079）：「傳送方式」預設全部送，網路卡住時畫面會排隊晚到（11-24 約一半時段晚 0.2–0.27 s 中位、最多 0.85 s）；「只送最新」讓晚到有上限但卡住時少幾張。phone.log 會記「手機相機：…」（相機能力、鏡頭列表、時間來源）和每 5 s 的手機端 JPEG 編碼時間、傳送緩衝、跳過張數。路由器有 5 GHz 時手機連 5 GHz（ESP32 只能 2.4 GHz）。
上車順序（080 實際跑過）：`calib_imu axes`（靜止 3 s → 前進 1 s → 停 → 左轉 3 s）→ `calib_imu tilt` 同位置轉 180° 兩次 `--write` → 錄影 / SLAM。原地轉校正要轉**整數圈、最後停回同一個畫面**（例如左轉 2 圈車頭回到同一個櫃子），只轉 0.7 圈時前後畫面沒有重疊、定不出陀螺儀比例。建圖要讓迴環修正作用，繞完**停回出發的位置和方向**最好；停不回去時，途中**再經過走過的地方**（例如繞兩圈，第二圈照第一圈的路線、同一個方向）找到的迴環也會用上（081，按 Enter 約 6 s 後）（完整模式；`view_vio_live.sh` 沒有迴環修正）。遙控網頁打得開但車子沒反應時，看終端有沒有「遙控網頁已連線」，沒有就 KILL 重開 `teleop_web.py`（TERM 不會退出）。
ESP32-CAM 當相機（072，未上機）：見 [firmware/esp32_cam/README.md](../firmware/esp32_cam/README.md)。

## 1. ESP32 韌體

1. 照 [firmware/esp32_car/README.md](../firmware/esp32_car/README.md) 接線（MPU6050 的 INT 腳一定要接）。
2. 複製 `secrets.example.h` 成 `secrets.h`，填 WiFi；燒錄；序列埠（115200）會印出 IP。
3. 車子放在地上不要動，跑自檢：
   ```bash
   pixi run python hw/esp32_selftest.py --ip <IP> --out outputs/hw_selftest.json
   ```
   通過條件：IMU 約 200 Hz、遺失封包 < 1%、重力約 9.81、往返時間中位數 < 20 ms。
   IMU 中途停掉時，韌體 100 ms 內會自己重新初始化 MPU6050（071 以前的韌體要按 EN 重開）；`esp32_bridge` 若一直警告「重新初始化過」，
   檢查 MPU6050 的 VCC / GND / SDA / SCL / INT 接線。
4. 把車架空（輪子離地），測馬達方向：
   ```bash
   pixi run python hw/esp32_selftest.py --ip <IP> --wheels-lifted
   ```
   方向錯的那一輪，對調該輪的兩條馬達線（或對調韌體的 IN 腳位）。

沒有硬體時可以用假的 ESP32 試整條流程：`pixi run python hw/fake_esp32.py` 後對 `127.0.0.1` 跑自檢。

## 2. 手機串流

1. 電腦：`pixi run phone`；手機 Chrome 開 `https://<電腦 IP>:8443`（憑證警告選繼續），允許相機與動作感測器。
2. 檢查：`pixi run phone` 的終端會定期印出「影像 Hz、IMU Hz、最小往返」；另開終端 `ros2 topic hz /imu/data`、
   `ros2 topic hz /camera/image_raw` 確認 ROS 端的頻率。（`tools/phone_e2e_check.py` 是不用手機的模擬測試，不是這一步。）
3. 實車第一版 IMU 用 MPU6050；手機 IMU 只錄下來（`/phone/imu`）。

## 3. 相機內參

1. 列印 [docs/assets/checkerboard_9x6_25mm.pdf](assets/checkerboard_9x6_25mm.pdf)（A4 橫式、「實際大小 / 100%」，不要「符合頁面」），量格子邊長，貼在硬板上。
2. 手機串流開著，執行：
   ```bash
   pixi run python tools/calibrate_camera.py --topic /camera/image_raw --square <實測邊長 m>
   ```
   棋盤格在畫面各處、不同距離與傾斜角度移動，**每個位置停 1 秒**（只收靜止的畫面，`--still-px`），收滿 40 張自動計算，
   結果寫進 `phone/phone_camera.yaml`；收到的畫面存在 `--save-dir`，可以用 `--images <資料夾>` 重算（合併幾次收集也行）。
   通過條件：重投影誤差（rms_px）< 0.5 px。
   - 手機裝在車上時鏡頭很低（070：離地 12 cm），棋盤格拿在空中只會出現在畫面上半部；畫面下半部要把貼在硬板上的棋盤格
     **平放或斜靠在車前地上 25–40 cm**。070 只用上半部 40 張時 fx 偏高 3%、cy 偏 22 px（交叉驗證看得出來），補地上 15 張後才定下來。
   - 紙要貼在硬板上：070 有一組捏著紙邊拍的（紙會彎）算出的 fx 差 5–7%。

## 4. 相機與 IMU 外參、時間差

- 先用第 0 步量的位置與朝向當初值（`hw/car.yaml` 的 `camera.xyz_in_base`、`camera.rpy_in_base_deg`）。
- 相機角度與時間差用 `hw/calib_cam_imu.py` 從一段錄影算（影像轉速對陀螺儀，不需要棋盤格或 Kalibr），步驟見 [TUNING.md](TUNING.md) 第 4 步。
- OpenVINS 仍開著線上校正（`calib_cam_extrinsics`、`calib_cam_timeoffset`），上面算的值是它的初值。

## 5. 第一次上車：只錄影（不讓它自己開）

```bash
ESP32_IP=<IP> RECORD_ONLY=1 pixi run bash scripts/run_real.sh
```

- 手機 Chrome 開終端印出的 https 網址、按開始；`topic_check.json` 要通過（影像 ≥ 10 Hz、IMU ≥ 150 Hz）。
- 另開終端遙控（`pixi run env ROS_DOMAIN_ID=70 python hw/teleop_key.py --topic /cmd_vel`；pixi 啟動時會把 ROS_DOMAIN_ID 設回 61，
  先 `export` 再 `pixi run` 沒有用，070）或網頁遙控（`pixi run env ROS_DOMAIN_ID=70 python hw/teleop_web.py --topic /cmd_vel`，
  另一台裝置的瀏覽器開 `http://<主機 IP>:8445`：搖桿 / 鍵盤、車上手機的畫面、放開就停）：先靜止 2 秒，
  再繞房間一圈（低速，但一直加減速、轉彎，見第 6 步第 2 點）、回到出發點同一個方向停 3 秒。Ctrl+C 結束，資料在 `outputs/real/real_<時間>/bag`。
- 回來後離線跑 OpenVINS（看到 `car/car.json` 就當實車錄影：沒有真值，改報路程和終點離出發點多遠）：
  ```bash
  pixi run bash scripts/run_openvins.sh outputs/real/real_<時間> try1
  ```
  `slam/try1/eval_try1.json` 的 `end_to_start_m`（繞一圈回到出發點時就是漂移）：模擬的單目有加減速時是路程的 0.5–3%（058），差不多在這個範圍、`estimate.tum` 沒有暴衝才往第 6 步。
  路程要用捲尺量的實際距離比（尺度）。加了編碼器以後再加 `OV_WHEEL=1`（直接用錄到的 `/wheel/odom`）比較。

沒有硬體時可以空跑整條流程：`FAKE_ESP32=1 RECORD_ONLY=1 PHONE_PORT=8444 pixi run bash scripts/run_real.sh`，
另開終端 `pixi run env ROS_DOMAIN_ID=70 python tools/phone_e2e_check.py --url wss://127.0.0.1:8444/ws --seconds 30` 模擬手機。

## 5b. 看畫面自動行駛（行為模仿 + 深度安全層，073）

不用 VIO、不用地圖：`drive/auto_drive.py` 每張畫面用行為模仿模型（`drive/train_policy.py` 訓練的左 / 直 / 右）決定方向，
單目深度看前方中間比 0.35 m 近就不往前（只轉向）。在只錄影模式裡一起開，整段照樣錄成 bag（含 `/auto_drive/status`）：

```bash
ESP32_IP=<IP> RECORD_ONLY=1 AUTO=1 TOPIC_TIMEOUT=900 pixi run bash scripts/run_real.sh
pixi run env ROS_DOMAIN_ID=70 python hw/teleop_web.py --topic /cmd_vel     # 另開終端；另一台裝置開 http://<主機 IP>:8445
```

- 自動駕駛啟動後是待命，不會自己開；網頁的「自動駕駛」區塊會先顯示模型判斷（左 / 直 / 右 的機率）和前方左 / 中 / 右的障礙距離，
  車子放在場地裡、看判斷合不合理再按「開始自動駕駛」。
- 一次最多 `AUTO_MAX_S` 秒（預設 30），時間到自己停、按鈕恢復；直走速度 `AUTO_V`（預設 0.15 m/s）。
- 推搖桿、按鍵盤、按停車、切到別的分頁、關掉網頁都會立刻停止自動駕駛（網頁斷線 0.5 s 內停）；手機畫面中斷 1 s 會停（中間只有上一張畫面看到前方夠空時才繼續往前，074）。
- 074 的行為：前方中間比 0.6 m 遠一律直走、近了才照模型轉（`approach_m`）；原地轉是轉 0.3 s、停 0.4 s 交替，要轉的一側 0.3 m 內有東西就改轉另一側；直走時畫面約 0.5 s 不變（頂到東西）就往空的一側轉 1.5 s。反光的金屬面深度看不出來，只能頂住後脫困；鏡頭下緣外（離鏡頭約 0.28 m 內）的矮東西看不到。
  還是要有人跟在車旁，急停就直接切馬達電源。
- 換模型：`AUTO_POLICY=outputs/policy/<名稱>/best.pt`。
- 想同時在主機看 SLAM：`pixi run bash scripts/view_vio_live.sh outputs/real/<run>`（只看、不影響開車；074 即時跑 4 次都發散，建圖改用錄影離線跑 `scripts/offline_map.sh`）。
  077 起預設 `FLOOR=1`：地板視覺里程當輪速計給 OpenVINS、平面 EKF（地板 + 陀螺儀）另外發 `/floor_ekf/odom`，輸出夾裡有 `floor_odom.csv`、`floor_ekf.tum`；結束時 `floor_ekf.log` 會印地板量測實際晚多少（緩衝 0.8 s 不夠時「晚到丟掉」會變多）。`FLOOR=0` 回到純 VIO。完整模式（建圖圈 + 導航）要用地板里程時 `run_real.sh` 加 `FLOOR=1`（預設 0，還沒實車測過）。

## 6. 建圖圈 + 導航（有人在旁監督）

```bash
ESP32_IP=<IP> pixi run bash scripts/run_real.sh
```

1. 等終端出現「建圖圈」提示，車子靜止 2 秒讓 VIO 初始化。
2. 另開終端遙控（`hw/teleop_key.py`，預設發到 `/cmd_vel_safe`，VIO 失效時 vio_guard 會停車）沿房間繞一圈，
   回到出發點、朝出發方向停好，回到 `run_real.sh` 的終端按 Enter：迴環修正 → 等地圖重建完（12-02 第 3 輪 2318 張約 7 s，082）→ 開始重新定位 → 鎖住地圖 → 啟動 Nav2。
   停不回出發點時：途中經過走過的地方（同方向）找到的迴環會在按 Enter 約 6 s 後用上，結果在 `loop_closure.json`（`"open": true`）。
   **沒有編碼器時（v1）要一直有加減速和轉彎**：起步先原地左右轉幾下、行進中每 1–2 m 改變速度或轉個彎，不要長時間等速直線。
   模擬（更新紀錄 058）的單目在等速直線（weak）的三份錄影全部發散（尺度 → 0），有加減速與轉彎（strong）時 ATE 0.2–0.3 m。
3. RViz 用「2D Goal Pose」（按住目標點、往車頭方向拖、放開）指定目標，車子自己規劃路線過去、到點轉到箭頭方向。
4. 急停：直接切馬達電源；Ctrl+C 結束。

## 7. 加裝後輪霍爾編碼器

見 [firmware/esp32_car/README.md](../firmware/esp32_car/README.md) 的「霍爾編碼器」：接線、韌體 `USE_ENCODERS 1`、檢查方向，
`hw/car.yaml` 的 `encoder.enabled: true`。模擬（更新紀錄 058）：單目在車速變化小時會發散，加編碼器可以救回來。

## 8. 舊的逐步試車（手動）

1. 架空輪子，用鍵盤或 RViz 送小的 `cmd_vel`，確認方向與速度大致對。
2. 放到地上，低速直線 1 m，看 `/slam/odom` 的距離是否接近 1 m（尺度）。
3. 短程點對點：RViz「2D Goal Pose」點 1–2 m 外的目標。

安全：ESP32 超過 300 ms 沒收到指令會停車；最可靠的急停是馬達電池線上的開關。
