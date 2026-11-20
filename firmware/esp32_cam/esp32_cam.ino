// ESP32-CAM（AI-Thinker，ESP32-S 模組 + OV2640 等）→ 電腦的 phone/phone_bridge.py（更新紀錄 072）
//
// 用手機網頁同一套 WebSocket 協定，電腦端不用另寫橋接：
//   - 連到 ws://BRIDGE_HOST:BRIDGE_PORT/ws（phone_bridge.py 要用 --no-tls 開在另一個埠，例如 8444）
//   - 每 500 ms 時鐘同步：送 {"type":"ping","t0":本機 ms}，收到 pong（含電腦時間 ts）後送 {"type":"sync","t0","t1","ts"}
//   - 影像：binary frame = 16 bytes 檔頭（<dII：拍攝時間 ms（double）、寬、高）+ JPEG
//   - 時間：fb->timestamp 是「開機後收到這張第一個 DMA 緩衝區的時間」（esp_timer），同步也用 esp_timer，同一個時鐘
// 好處（相對手機）：相機可以鎖死在車上（相機–IMU 角度不會每次裝都變）、可以手動設短曝光減少動態模糊、時間戳在 ESP32 上記
//
// 板子：Arduino IDE 選「AI Thinker ESP32-CAM」（或 ESP32 Dev Module + PSRAM Enabled），Partition 用 Huge APP。
// 燒錄：ESP32-CAM-MB 底座插 USB；或 USB 轉 TTL（5V、GND、U0R、U0T）+ IO0 接 GND 再按 RST 進燒錄模式，燒完拔掉 IO0 跳線再按 RST。
// WiFi 帳密放 secrets.h（不進 git），複製 secrets.example.h 修改；和車上 ESP32 同一個 2.4 GHz WiFi。

#include <WiFi.h>
#include "esp_camera.h"
#include "esp_timer.h"
#include "secrets.h"

// ---- 設定 ------------------------------------------------------------------
#ifndef BRIDGE_HOST
#define BRIDGE_HOST "192.168.50.153"   // 跑 phone_bridge.py 的電腦
#endif
#ifndef BRIDGE_PORT
#define BRIDGE_PORT 8444
#endif
const framesize_t FRAME_SIZE = FRAMESIZE_VGA;   // 640×480（相機內參照這個解析度校正）
const int JPEG_QUALITY = 12;                     // 0–63，越小越清楚、檔案越大
const float TARGET_FPS = 15.0f;                  // 上限；WiFi 不夠快時實際會更低
// 曝光：MANUAL_EXPOSURE 1 時關自動曝光，AEC_VALUE（0–1200，單位約為一條掃描線時間）越小越不糊、越暗；GAIN 0–30 補亮度
#define MANUAL_EXPOSURE 0
const int AEC_VALUE = 300;
const int GAIN = 8;
const bool VFLIP = false, HMIRROR = false;       // 依裝的方向調，讓畫面上方朝上

// ---- AI-Thinker ESP32-CAM 腳位 -----------------------------------------------
#define PWDN_GPIO_NUM 32
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM 0
#define SIOD_GPIO_NUM 26
#define SIOC_GPIO_NUM 27
#define Y9_GPIO_NUM 35
#define Y8_GPIO_NUM 34
#define Y7_GPIO_NUM 39
#define Y6_GPIO_NUM 36
#define Y5_GPIO_NUM 21
#define Y4_GPIO_NUM 19
#define Y3_GPIO_NUM 18
#define Y2_GPIO_NUM 5
#define VSYNC_GPIO_NUM 25
#define HREF_GPIO_NUM 23
#define PCLK_GPIO_NUM 22
#define FLASH_LED_GPIO 4

WiFiClient client;
bool ws_open = false;
char sensor_name[16] = "unknown";
uint32_t frames_sent = 0, frames_skipped = 0, last_report_ms = 0, last_ping_ms = 0;
uint32_t next_frame_us = 0;

double now_ms() { return esp_timer_get_time() / 1000.0; }

const char *pid_name(uint16_t pid) {
  switch (pid) {
    case OV2640_PID: return "OV2640";
    case OV3660_PID: return "OV3660";
    case OV5640_PID: return "OV5640";
    case GC2145_PID: return "GC2145";
    case OV7725_PID: return "OV7725";
    default: return "unknown";
  }
}

bool camera_init() {
  camera_config_t c = {};
  c.ledc_channel = LEDC_CHANNEL_0;
  c.ledc_timer = LEDC_TIMER_0;
  c.pin_d0 = Y2_GPIO_NUM; c.pin_d1 = Y3_GPIO_NUM; c.pin_d2 = Y4_GPIO_NUM; c.pin_d3 = Y5_GPIO_NUM;
  c.pin_d4 = Y6_GPIO_NUM; c.pin_d5 = Y7_GPIO_NUM; c.pin_d6 = Y8_GPIO_NUM; c.pin_d7 = Y9_GPIO_NUM;
  c.pin_xclk = XCLK_GPIO_NUM; c.pin_pclk = PCLK_GPIO_NUM; c.pin_vsync = VSYNC_GPIO_NUM; c.pin_href = HREF_GPIO_NUM;
  c.pin_sccb_sda = SIOD_GPIO_NUM; c.pin_sccb_scl = SIOC_GPIO_NUM;
  c.pin_pwdn = PWDN_GPIO_NUM; c.pin_reset = RESET_GPIO_NUM;
  c.xclk_freq_hz = 20000000;
  c.pixel_format = PIXFORMAT_JPEG;
  c.frame_size = FRAME_SIZE;
  c.jpeg_quality = JPEG_QUALITY;
  c.fb_count = 2;
  c.fb_location = CAMERA_FB_IN_PSRAM;
  c.grab_mode = CAMERA_GRAB_LATEST;   // 永遠拿最新的一張，送不及就丟舊的
  if (!psramFound()) {
    Serial.println("沒有 PSRAM：改用 320×240、單緩衝（板子不是 AI-Thinker 或 PSRAM 沒開）");
    c.frame_size = FRAMESIZE_QVGA; c.fb_count = 1; c.fb_location = CAMERA_FB_IN_DRAM;
  }
  esp_err_t err = esp_camera_init(&c);
  if (err != ESP_OK) {
    Serial.printf("相機初始化失敗 0x%x：檢查排線有沒有插好、板子型號（腳位是 AI-Thinker 的）\n", err);
    return false;
  }
  sensor_t *s = esp_camera_sensor_get();
  strncpy(sensor_name, pid_name(s->id.PID), sizeof(sensor_name) - 1);
  Serial.printf("感光元件：%s（PID 0x%04x）\n", sensor_name, s->id.PID);
  s->set_vflip(s, VFLIP);
  s->set_hmirror(s, HMIRROR);
#if MANUAL_EXPOSURE
  s->set_exposure_ctrl(s, 0);
  s->set_aec_value(s, AEC_VALUE);
  s->set_gain_ctrl(s, 0);
  s->set_agc_gain(s, GAIN);
  Serial.printf("手動曝光 aec %d、gain %d\n", AEC_VALUE, GAIN);
#else
  Serial.println("自動曝光");
#endif
  return true;
}

// ---- 最小 WebSocket 用戶端（RFC 6455）：只用到文字 / 二進位 / ping / close -------------------
// 用戶端送出的 frame 必須設遮罩位元；遮罩金鑰用 0（XOR 不改內容，省一次複製 30 KB 的 JPEG），伺服器不檢查金鑰內容。

bool ws_send_header(uint8_t opcode, size_t len) {
  uint8_t h[14];
  size_t n = 0;
  h[n++] = 0x80 | opcode;
  if (len < 126) {
    h[n++] = 0x80 | len;
  } else if (len < 65536) {
    h[n++] = 0x80 | 126; h[n++] = len >> 8; h[n++] = len & 0xff;
  } else {
    h[n++] = 0x80 | 127;
    for (int i = 7; i >= 0; i--) h[n++] = (i < 4) ? (len >> (8 * i)) & 0xff : 0;
  }
  h[n++] = 0; h[n++] = 0; h[n++] = 0; h[n++] = 0;   // 遮罩金鑰 0
  return client.write(h, n) == n;
}

bool ws_send_text(const char *s) {
  size_t len = strlen(s);
  return ws_send_header(0x1, len) && client.write((const uint8_t *)s, len) == len;
}

bool ws_connect() {
  if (!client.connect(BRIDGE_HOST, BRIDGE_PORT, 3000)) {
    Serial.printf("連不到 %s:%d（phone_bridge 要用 --no-tls --port %d 開著）\n", BRIDGE_HOST, BRIDGE_PORT, BRIDGE_PORT);
    return false;
  }
  client.setNoDelay(true);
  client.printf("GET /ws HTTP/1.1\r\nHost: %s:%d\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                "Sec-WebSocket-Key: c2xhbWRlbW8tZXNwMzJjYQ==\r\nSec-WebSocket-Version: 13\r\n\r\n", BRIDGE_HOST, BRIDGE_PORT);
  String status = client.readStringUntil('\n');
  if (status.indexOf(" 101") < 0) {
    Serial.printf("WebSocket 交握失敗：%s\n", status.c_str());
    client.stop();
    return false;
  }
  while (client.connected()) {   // 跳過其餘的回應標頭
    String line = client.readStringUntil('\n');
    if (line.length() <= 1) break;
  }
  char hello[256];
  sensor_t *s = esp_camera_sensor_get();
  framesize_t fs = s->status.framesize;
  int w = fs == FRAMESIZE_VGA ? 640 : fs == FRAMESIZE_QVGA ? 320 : 0, h = fs == FRAMESIZE_VGA ? 480 : fs == FRAMESIZE_QVGA ? 240 : 0;
  snprintf(hello, sizeof(hello),
           "{\"type\":\"hello\",\"userAgent\":\"esp32-cam %s\",\"imuSource\":\"none\",\"video\":{\"width\":%d,\"height\":%d,\"frameRate\":%.0f},"
           "\"manualExposure\":%d,\"aec\":%d,\"gain\":%d,\"jpegQuality\":%d}",
           sensor_name, w, h, TARGET_FPS, MANUAL_EXPOSURE, AEC_VALUE, GAIN, JPEG_QUALITY);
  ws_send_text(hello);
  Serial.printf("已連上 %s:%d\n", BRIDGE_HOST, BRIDGE_PORT);
  return true;
}

double json_number(const char *s, const char *key) {
  const char *p = strstr(s, key);
  if (!p) return NAN;
  p = strchr(p + strlen(key), ':');
  return p ? strtod(p + 1, nullptr) : NAN;
}

// 讀伺服器送來的 frame（不阻塞：沒有完整標頭就先回來）。收到 pong 時送 sync。
void ws_poll() {
  while (client.available() >= 2) {
    uint8_t b0 = client.read(), b1 = client.read();
    uint8_t opcode = b0 & 0x0f;
    uint64_t len = b1 & 0x7f;
    if (len == 126) { len = (client.read() << 8) | client.read(); }
    else if (len == 127) { len = 0; for (int i = 0; i < 8; i++) len = (len << 8) | client.read(); }
    bool masked = b1 & 0x80;
    uint8_t mask[4] = {0, 0, 0, 0};
    if (masked) client.readBytes(mask, 4);
    static char buf[512];
    size_t keep = len < sizeof(buf) - 1 ? len : sizeof(buf) - 1;
    size_t got = client.readBytes((uint8_t *)buf, keep);
    for (size_t i = 0; i < got; i++) buf[i] ^= mask[i % 4];
    buf[got] = 0;
    for (uint64_t i = keep; i < len; i++) client.read();   // 太長的直接丟
    if (opcode == 0x1 && strstr(buf, "\"pong\"")) {
      double t0 = json_number(buf, "\"t0\""), ts = json_number(buf, "\"ts\""), t1 = now_ms();
      char msg[160];
      snprintf(msg, sizeof(msg), "{\"type\":\"sync\",\"t0\":%.3f,\"t1\":%.3f,\"ts\":%.6f}", t0, t1, ts);
      ws_send_text(msg);
    } else if (opcode == 0x1 && strstr(buf, "\"busy\"")) {
      Serial.printf("電腦拒絕：%s（同時只收一台）\n", buf);
    } else if (opcode == 0x9) {        // ping → pong
      ws_send_header(0xA, got);
      client.write((uint8_t *)buf, got);
    } else if (opcode == 0x8) {        // close
      client.stop();
    }
  }
}

void setup() {
  Serial.begin(115200);
  delay(200);
  pinMode(FLASH_LED_GPIO, OUTPUT);
  digitalWrite(FLASH_LED_GPIO, LOW);   // 閃光燈關著（很亮、很燙）
  if (!camera_init()) {
    delay(3000);
    ESP.restart();
  }
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);                // 省電模式會讓影像延遲忽大忽小
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print("連 WiFi");
  while (WiFi.status() != WL_CONNECTED) { delay(300); Serial.print("."); }
  Serial.printf("\nIP %s、訊號 %d dBm\n", WiFi.localIP().toString().c_str(), WiFi.RSSI());
}

void loop() {
  if (!client.connected()) {
    if (ws_open) Serial.println("連線中斷，重連");
    ws_open = ws_connect();
    if (!ws_open) { delay(1000); return; }
    last_ping_ms = 0;
  }
  ws_poll();
  uint32_t ms = millis();
  if (ms - last_ping_ms >= 500) {      // 時鐘同步（phone_bridge 取 30 秒內往返最短的樣本）
    char msg[64];
    snprintf(msg, sizeof(msg), "{\"type\":\"ping\",\"t0\":%.3f}", now_ms());
    ws_send_text(msg);
    last_ping_ms = ms;
  }
  uint32_t us = (uint32_t)esp_timer_get_time();
  if ((int32_t)(us - next_frame_us) < 0) { delay(1); return; }
  next_frame_us = us + (uint32_t)(1e6f / TARGET_FPS);
  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) { frames_skipped++; return; }
  uint8_t head[16];
  double t_ms = fb->timestamp.tv_sec * 1000.0 + fb->timestamp.tv_usec / 1000.0;
  uint32_t w = fb->width, h = fb->height;
  memcpy(head, &t_ms, 8); memcpy(head + 8, &w, 4); memcpy(head + 12, &h, 4);   // ESP32 是 little-endian，和 <dII 相同
  bool ok = ws_send_header(0x2, 16 + fb->len) && client.write(head, 16) == 16 && client.write(fb->buf, fb->len) == fb->len;
  esp_camera_fb_return(fb);
  if (ok) frames_sent++; else { frames_skipped++; client.stop(); }
  if (ms - last_report_ms >= 5000) {
    Serial.printf("送出 %.1f 張/秒、失敗 %lu、訊號 %d dBm\n", frames_sent * 1000.0 / (ms - last_report_ms), (unsigned long)frames_skipped, WiFi.RSSI());
    frames_sent = frames_skipped = 0;
    last_report_ms = ms;
  }
}
