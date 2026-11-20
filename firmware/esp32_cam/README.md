# ESP32-CAM 影像韌體（更新紀錄 072）

AI-Thinker ESP32-CAM（模組上印 ESP32-S、背面有 SD 卡槽）負責影像，NodeMCU-32S（`firmware/esp32_car`）仍負責 MPU6050 與馬達。
兩塊之間**不接線**：各自連同一個 2.4 GHz WiFi，電腦分別對時。

## 接線

平常裝在車上只接電源：

| ESP32-CAM | 接到 |
| --- | --- |
| 5V | 行動電源 5V（不要接 L298N 的 5V：馬達用力時電壓會掉，ESP32-CAM 開 WiFi + 相機的電流尖峰更大） |
| GND | 行動電源 GND |

不要把 5V 接到 3.3V 或 VCC 腳；其他腳位都不接（GPIO 0 / 2 / 12 是開機設定腳、4 是閃光燈、13–15 是 SD 卡）。
鏡頭鎖死在車上（螺絲 / 熱熔膠），朝前、畫面要正；相機–IMU 角度就不會每次裝都變。

燒錄（擇一）：

- ESP32-CAM-MB 底座：插上、USB 接電腦。
- USB 轉 TTL（邏輯電壓 3.3 V）：5V → 5V、GND → GND、TX → U0R（GPIO3）、RX → U0T（GPIO1）；IO0 接 GND 後按 RST 進燒錄模式，燒完拔掉 IO0 跳線再按 RST。

## 燒錄設定

- `secrets.h`：複製 `secrets.example.h`，填和車上 ESP32 同一組 WiFi（`secrets.h` 不進 git）。
- Arduino IDE：開發板「AI Thinker ESP32-CAM」、分割區「Huge APP」。本機檢查編譯：
  `arduino-cli compile -b esp32:esp32:esp32cam firmware/esp32_cam`（工具鏈在 third_party/arduino，見 scripts/build_firmware.sh）。
- 檔案開頭的設定：`BRIDGE_HOST`（跑 phone_bridge 的電腦，預設 192.168.50.153）、`BRIDGE_PORT`（8444）、解析度（640×480）、
  `TARGET_FPS`（15）、`MANUAL_EXPOSURE` / `AEC_VALUE` / `GAIN`（手動短曝光，減少開車時的動態模糊）、`VFLIP` / `HMIRROR`。

## 電腦端

用手機網頁同一套協定，電腦端沿用 `phone/phone_bridge.py`，只是不加密、開在另一個埠：

```bash
pixi run env ROS_DOMAIN_ID=70 python phone/phone_bridge.py --no-tls --port 8444 --imu-topic /phone/imu \
  --expect-size 640x480 --camera-config <ESP32-CAM 的內參 yaml>
```

序列埠（115200）開機會印感光元件型號（OV2640 / OV3660 / OV5640 / GC2145…）、IP、WiFi 訊號，連上後每 5 秒印送出張數。

## 狀態

本機編譯無警告（31%）；用模擬用戶端（照韌體協定的 Python）測過電腦端收得到（90 / 90 張）。還沒在硬體上跑過；
`run_real.sh` 還沒有切換成 ESP32-CAM 的選項，內參要用 `tools/calibrate_camera.py` 校正。
