# ESP32 小車韌體

MPU6050 IMU 串流 + 差速馬達控制，全部走 UDP；主機端是 `hw/esp32_bridge.py`。

## 接線

| 元件 | 腳位 |
| --- | --- |
| L298N 左輪 | ENA=14、IN1=27、IN2=26 |
| L298N 右輪 | ENB=32、IN3=25、IN4=33 |
| MPU6050 | SDA=21、SCL=22、INT=19、VCC=3.3V、GND |
| 後輪霍爾編碼器（選用） | 左 A=16、B=17；右 A=18、B=23；VCC 3.3V、GND |

實車 v1（更新紀錄 070）車頭改到原本的車尾、左右馬達也對調，L298N 輸入實際接成 14→ENA、26→IN1、27→IN2、33→IN3、25→IN4、32→ENB；
接法以「地上往前送指令、車子往車頭走，左轉是逆時針」為準，不一定照上表。

馬達腳位與舊版 `lingbot_map/car/car/esp32_motor_control.ino` 相同。不同之處：ENA/ENB 改成 PWM 調速（舊版固定拉高，只能全速）。
INT 腳一定要接：IMU 時間戳在資料就緒中斷裡記錄，精度決定 VIO 能不能用。

### 霍爾編碼器（TT 霍爾編碼器馬達，裝在兩個後輪，更新紀錄 060）

1. 照上表接 A / B 相；編碼器板用 5V 供電時，先確認 A / B 輸出是開集極（靠 ESP32 內部上拉到 3.3V）或本來就是 3.3V 準位，ESP32 腳位不耐 5V。
2. 韌體開頭 `#define USE_ENCODERS 0` 改成 1（要 Arduino ESP32 核心 3.x，用到 ESP-IDF 5 的 PCNT 驅動）。
3. 架空輪子、往前送指令，看 `hw/esp32_bridge.py` 印的輪速是正的；哪一輪是負的就改韌體的 `ENC_L_SIGN` / `ENC_R_SIGN`。
4. `hw/car.yaml` 的 `encoder.enabled` 改成 true、`counts_per_rev` 照馬達規格（輪子轉一圈的 4 倍頻脈衝數），`scripts/run_real.sh` 會自動開 OpenVINS 的輪速量測。

## 燒錄

1. 複製 `secrets.example.h` 成 `secrets.h`，填入 WiFi 帳密（`secrets.h` 不會進 git）。
2. Arduino IDE 安裝 ESP32 板（esp32 by Espressif，2.x 或 3.x 都可以），開發板選 ESP32 Dev Module。
3. 燒錄後開序列埠（115200），會印出 IP。

## 主機端

```bash
pixi run python hw/esp32_bridge.py --ros-args -p esp32_ip:=<序列埠印出的 IP>
```

- 每 5 秒印出 IMU 頻率（應約 200 Hz）、遺失封包數、最短往返時間。
- `track_width`、`max_wheel_speed`、`min_duty` 要實測後設定（見 `hw/esp32_bridge.py`）；用 `scripts/run_real.sh` 時從 `hw/car.yaml` 讀。
- `imu_axes`：MPU6050 晶片軸和車身軸（x 前、y 左、z 上）不同時填，例如晶片 x 朝左、y 朝後裝是 `"-y,x,z"`（`hw/car.yaml` 的 `imu.axes`）。

## 安全

- 超過 300 ms 沒收到指令就停車；WiFi 斷線也停車。主機節點結束時會先送一次 0。
- MPU6050 超過 100 ms 沒有資料（資料就緒中斷停了），韌體會重開 I2C、重新初始化 MPU6050，之後 1 秒的 IMU 封包帶旗標 bit3；
  主機端 `esp32_bridge` 看到旗標或 5 秒沒有 IMU 時會警告（更新紀錄 071）。以前遇到只能按 EN 重開。
- 實體急停：最可靠的做法是在馬達電池線上串一個開關，直接斷電。
  若另外接常閉開關到 GND，把韌體的 `ESTOP_PIN` 設成該腳位（開路 = 急停）。
- 第一次測試先把車架空，確認左右輪方向正確（`cmd_vel` 正的線速度兩輪都要往前）。

## 時間戳

- MPU6050 內部低通濾波（44 Hz）有約 4.9 ms 群延遲；這個固定延遲加上 WiFi 的不對稱延遲，
  由 OpenVINS 的線上時間差校正（`calib_cam_timeoffset: true`）或 Kalibr 吸收。
- 階段 5 的故障注入矩陣（`scripts/run_fault_matrix.sh`）量測時間偏移、抖動對 VIO 的影響，用來確認這套同步方式夠不夠。

## 狀態

`bash scripts/build_firmware.sh` 用 esp32 核心 3.0.7 編譯通過（無警告，程式空間 71%）；核心 2.x 的分支未編譯過。
實體硬體（NodeMCU-32S，Arduino IDE、esp32 核心 3.3.12 燒錄）：IMU 200 Hz、馬達、IMU 自動重新初始化都測過（070、071）。
封包格式由 `tests/test_hw.py` 檢查與主機端一致。燒錄時出現 `Write timeout`：確認序列埠、關掉序列埠監控、Upload Speed 改 115200、按住 BOOT。
