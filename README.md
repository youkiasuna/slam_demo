# SLAM Demo：單目相機 + IMU 的 SLAM 與導航

用一台手機相機加上 IMU（MPU6050 或手機內建 IMU），讓差速小車在室內即時定位、建圖，
並在地圖上點選目標後自動導航。所有運算在訓練機上遠端執行。

開發順序：先在 Gazebo 模擬中完成 SLAM 與導航，再接上實體硬體（手機、ESP32、MPU6050）。

## 架構

```text
相機影像 + IMU ──► SLAM（ORB-SLAM3 或 OpenVINS，比較後擇一）──► 公尺尺度位姿 + 地圖座標系
                         │
深度（多幀融合）◄──────────┘
                         ▼
                   Occupancy grid
                         ▼
          Nav2（全域規劃 + 差速控制器 + 碰撞監控）◄── RViz 點選目標
                         ▼
                    /cmd_vel → Gazebo（之後換成 ESP32）
```

原則：

- Gazebo 真值（`/sim/truth_odom`、深度相機）只給評估程式與資料收集用的駕駛，不進入 SLAM 或導航。
- 實車沒有輪速編碼器，所以模擬也不提供輪式里程計給 SLAM / 導航。
- 輸出（場景、錄影、評估結果）一律寫到 `outputs/`，不進 git。

## 階段

詳細待辦與通過條件見 [docs/PLAN.md](docs/PLAN.md)。

| 階段 | 內容 | 狀態 |
| --- | --- | --- |
| 0 | 專案骨架、pixi 環境 | 完成 |
| 1 | Gazebo 場景：紋理、MPU6050 噪聲 IMU、資料收集路線、錄影 | 完成 |
| 2 | SLAM 比較：ORB-SLAM3 vs OpenVINS（ATE / RPE / 尺度 / 延遲 / 跟丟） | 完成：選定 OpenVINS |
| 3 | 建圖：SLAM 位姿 + 深度 → occupancy grid，與真值比較 | 進行中 |
| 4 | 導航：RViz 點目標 → Nav2 → 到達，5 個目標來回無碰撞 | 進行中 |
| 5 | 故障注入：IMU 時間偏移與抖動、掉幀、WiFi 延遲 | 未開始 |
| 6 | 實機：ESP32 IMU 韌體、手機串流、Kalibr 校正、監督下試車 | 手機串流程式完成，待實機測試 |

## 環境

使用 [pixi](https://pixi.sh)，環境裝在專案內的 `.pixi/`，不影響 conda。

```bash
cd /media/ee303/1tb/slam_demo
pixi install          # ROS 2 Jazzy、Gazebo Harmonic、Nav2 等
pixi run test         # 單元測試
```

## 產生模擬場景

```bash
pixi run python sim/generate_world.py --seed 42 --output outputs/worlds/seed_42
pixi run gz sdf -k outputs/worlds/seed_42.sdf
```

常用選項：

| 選項 | 說明 |
| --- | --- |
| `--imu-mount chassis` / `phone` | IMU 裝在車身中央（MPU6050 on ESP32）或與相機同位置（手機內建） |
| `--layout loop` / `random` | `loop` 保留繞牆走廊給資料收集；`random` 障礙物任意擺放，給導航測試 |
| `--no-texture` | 素面牆與地板，作為對照組 |
| `--no-depth` | 不產生真值深度相機 |

輸出 `.sdf`（Gazebo 世界）、`.urdf`（機構 TF）、`.json`（障礙物、相機內參、IMU 噪聲參數）。

## 更新紀錄

每次更新的完整說明在 [docs/updates/](docs/updates/)，摘要見 [CHANGELOG.md](CHANGELOG.md)。
