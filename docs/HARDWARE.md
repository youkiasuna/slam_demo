# 實機上線步驟

照順序做，每一步都有檢查方法。前一步沒通過不要往下。

## 0. 量測小車（填進設定前先記下來）

| 項目 | 用途 | 預設（Gazebo 車模） |
| --- | --- | --- |
| 左右輪距（輪胎中心到中心） | `hw/esp32_bridge.py` 的 `track_width` | 0.20 m |
| base_link 離地高度（底盤中心） | `nav/slam_tf_bridge.py` 的 `base_height_m`（平面約束用） | 0.067 m |
| 手機後鏡頭相對 base_link 的位置與朝向 | 相機外參初值 | — |
| MPU6050 相對 base_link 的位置與軸向 | IMU 外參初值 | — |

## 1. ESP32 韌體

1. 照 [firmware/esp32_car/README.md](../firmware/esp32_car/README.md) 接線（MPU6050 的 INT 腳一定要接）。
2. 複製 `secrets.example.h` 成 `secrets.h`，填 WiFi；燒錄；序列埠（115200）會印出 IP。
3. 車子放在地上不要動，跑自檢：
   ```bash
   pixi run python hw/esp32_selftest.py --ip <IP> --out outputs/hw_selftest.json
   ```
   通過條件：IMU 約 200 Hz、遺失封包 < 1%、重力約 9.81、往返時間中位數 < 20 ms。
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
3. 手機 IMU 若只有約 60 Hz 且時間戳不穩，就用 MPU6050（階段 5 的故障注入矩陣會給出能容忍的抖動與偏移）。

## 3. 相機內參

1. 列印 [docs/assets/checkerboard_9x6_25mm.pdf](assets/checkerboard_9x6_25mm.pdf)（A4 橫式、「實際大小 / 100%」，不要「符合頁面」），量格子邊長，貼在硬板上。
2. 手機串流開著，執行：
   ```bash
   pixi run python tools/calibrate_camera.py --topic /camera/image_raw --square <實測邊長 m>
   ```
   棋盤格在畫面各處、不同距離與傾斜角度慢慢移動，收滿 40 張自動計算，結果寫進 `phone/phone_camera.yaml`。
   通過條件：重投影誤差（rms_px）< 0.5 px。

## 4. 相機與 IMU 外參、時間差

- 先用第 0 步量的位置與朝向當初值（`phone/phone_camera.yaml` 的 `T_imu_cam`，或 MPU6050 版的外參）。
- OpenVINS 已開線上校正（`calib_cam_extrinsics`、`calib_cam_timeoffset`），開機後先拿著車（或推著車）做幾次
  轉動與前後移動，讓外參與時間差收斂；收斂後的值記下來更新初值。
- 這台機器沒有 Docker，所以不用 Kalibr。若之後需要更精確的離線校正，再另外處理。

## 5. 試車（有人在旁監督）

1. 架空輪子，用鍵盤或 RViz 送小的 `cmd_vel`，確認方向與速度大致對。
2. 放到地上，低速直線 1 m，看 `/slam/odom` 的距離是否接近 1 m（尺度）。
3. 短程點對點：RViz「2D Goal Pose」點 1–2 m 外的目標。

安全：ESP32 超過 300 ms 沒收到指令會停車；最可靠的急停是馬達電池線上的開關。
