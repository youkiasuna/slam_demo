// slam_demo 小車韌體：MPU6050 IMU 串流 + 差速馬達控制，全部走 UDP。
//
// IMU：MPU6050 以 200 Hz 取樣（內部 DLPF 44 Hz），用資料就緒中斷記錄 ESP32 的 µs 時間戳，
//      每 10 筆打包成一個 UDP 封包送給主機。主機用往返量測（SYNC）把 ESP32 時間換成主機時間。
// 馬達：主機以約 20 Hz 送左右輪 duty（-1..1）。超過 WATCHDOG_MS 沒收到指令就停車。
// 主機位址不寫死：IMU 封包送給最後一個傳指令或 SYNC 來的位址。
//
// 封包格式（little-endian）見 hw/esp32_bridge.py，兩邊要一起改。
//
// 接線（與舊版 car/esp32_motor_control.ino 相同的馬達腳位）：
//   L298N：ENA=14 IN1=27 IN2=26（左）  IN3=25 IN4=33 ENB=32（右）
//   MPU6050：SDA=21 SCL=22 INT=19，VCC 3.3V
//
// WiFi 帳密放在 secrets.h（不進 git），複製 secrets.example.h 修改。

#include <Arduino.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <Wire.h>
#include <esp_timer.h>

#include "secrets.h"

// ---- 腳位與參數 -------------------------------------------------------------
const uint8_t ENA = 14, IN1 = 27, IN2 = 26;
const uint8_t IN3 = 25, IN4 = 33, ENB = 32;
const uint8_t I2C_SDA = 21, I2C_SCL = 22, MPU_INT = 19;
// 急停：最可靠的做法是直接切斷馬達電源。若另外接一個常閉開關到 GND，把 ESTOP_PIN 設成該腳位（開路 = 急停）
const int ESTOP_PIN = -1;

const uint16_t UDP_PORT = 9870;
const uint32_t WATCHDOG_MS = 300;
const uint32_t PWM_FREQ = 20000;
const uint8_t PWM_BITS = 10;
const uint8_t IMU_BATCH = 10;

const uint8_t MPU_ADDR = 0x68;

// ---- 封包 -------------------------------------------------------------------
#pragma pack(push, 1)
struct ImuSample {
  uint64_t t_us;
  int16_t accel[3];
  int16_t gyro[3];
};
struct ImuPacket {        // 'I'
  char type;
  uint8_t count;
  uint8_t flags;          // bit0 watchdog 停車中、bit1 急停、bit2 有 I2C 錯誤
  uint8_t reserved;
  uint32_t seq;
  ImuSample samples[IMU_BATCH];
};
struct CmdPacket {        // 'C'
  char type;
  uint8_t reserved[3];
  uint32_t seq;
  float left;
  float right;
};
struct SyncRequest {      // 'S'
  char type;
  uint8_t reserved[3];
  uint32_t seq;
  uint64_t host_ns;
};
struct SyncReply {        // 'Y'
  char type;
  uint8_t reserved[3];
  uint32_t seq;
  uint64_t host_ns;
  uint64_t esp_us;
};
#pragma pack(pop)

WiFiUDP udp;
IPAddress host_ip;
uint16_t host_port = 0;

volatile bool imu_ready = false;
volatile uint64_t imu_ready_us = 0;
ImuPacket imu_packet;
uint32_t imu_seq = 0;
bool i2c_error = false;

uint32_t last_cmd_ms = 0;
bool stopped_by_watchdog = true;

// ---- MPU6050 ----------------------------------------------------------------
void IRAM_ATTR on_mpu_int() {
  imu_ready_us = esp_timer_get_time();
  imu_ready = true;
}

bool mpu_write(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(value);
  return Wire.endTransmission() == 0;
}

bool mpu_init() {
  bool ok = mpu_write(0x6B, 0x80);   // reset
  delay(100);
  ok &= mpu_write(0x6B, 0x01);       // 時鐘來源：X 軸陀螺儀 PLL
  ok &= mpu_write(0x1A, 0x03);       // DLPF：加速度 44 Hz、陀螺儀 42 Hz（群延遲約 4.9 ms，由時間差校正吸收）
  ok &= mpu_write(0x19, 4);          // 1 kHz / (1 + 4) = 200 Hz
  ok &= mpu_write(0x1B, 0x08);       // 陀螺儀 ±500 °/s（65.5 LSB/(°/s)）
  ok &= mpu_write(0x1C, 0x08);       // 加速度 ±4 g（8192 LSB/g）
  ok &= mpu_write(0x37, 0x10);       // INT 腳：讀任何暫存器就清除
  ok &= mpu_write(0x38, 0x01);       // 開啟資料就緒中斷
  return ok;
}

bool mpu_read(ImuSample &s) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0 || Wire.requestFrom(MPU_ADDR, (uint8_t)14) != 14) {
    return false;
  }
  uint8_t b[14];
  for (int i = 0; i < 14; i++) b[i] = Wire.read();
  for (int i = 0; i < 3; i++) {
    s.accel[i] = (int16_t)((b[2 * i] << 8) | b[2 * i + 1]);
    s.gyro[i] = (int16_t)((b[8 + 2 * i] << 8) | b[9 + 2 * i]);   // 跳過溫度（位元組 6、7）
  }
  return true;
}

// ---- 馬達 -------------------------------------------------------------------
void pwm_attach(uint8_t pin) {
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcAttach(pin, PWM_FREQ, PWM_BITS);
#else
  static uint8_t channel = 0;
  ledcSetup(channel, PWM_FREQ, PWM_BITS);
  ledcAttachPin(pin, channel);
  channel++;
#endif
}

void pwm_write(uint8_t pin, uint32_t duty) {
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcWrite(pin, duty);
#else
  ledcWrite(pin == ENA ? 0 : 1, duty);
#endif
}

void set_wheel(uint8_t en, uint8_t in_a, uint8_t in_b, float duty) {
  duty = constrain(duty, -1.0f, 1.0f);
  digitalWrite(in_a, duty > 0 ? HIGH : LOW);
  digitalWrite(in_b, duty < 0 ? HIGH : LOW);
  pwm_write(en, (uint32_t)(fabsf(duty) * ((1 << PWM_BITS) - 1)));
}

void stop_motors() {
  set_wheel(ENA, IN1, IN2, 0.0f);
  set_wheel(ENB, IN3, IN4, 0.0f);
}

bool estop_active() {
  return ESTOP_PIN >= 0 && digitalRead(ESTOP_PIN) == HIGH;
}

// ---- UDP --------------------------------------------------------------------
void handle_udp() {
  int size = udp.parsePacket();
  while (size > 0) {
    uint8_t buf[64];
    int n = udp.read(buf, sizeof(buf));
    host_ip = udp.remoteIP();
    host_port = udp.remotePort();
    if (n == sizeof(CmdPacket) && buf[0] == 'C') {
      CmdPacket cmd;
      memcpy(&cmd, buf, sizeof(cmd));
      last_cmd_ms = millis();
      if (estop_active()) {
        stop_motors();
      } else {
        set_wheel(ENA, IN1, IN2, cmd.left);
        set_wheel(ENB, IN3, IN4, cmd.right);
        stopped_by_watchdog = false;
      }
    } else if (n == sizeof(SyncRequest) && buf[0] == 'S') {
      SyncRequest req;
      memcpy(&req, buf, sizeof(req));
      SyncReply reply = {'Y', {0, 0, 0}, req.seq, req.host_ns, (uint64_t)esp_timer_get_time()};
      udp.beginPacket(host_ip, host_port);
      udp.write((const uint8_t *)&reply, sizeof(reply));
      udp.endPacket();
    }
    size = udp.parsePacket();
  }
}

void send_imu_batch() {
  imu_packet.type = 'I';
  imu_packet.flags = (stopped_by_watchdog ? 1 : 0) | (estop_active() ? 2 : 0) | (i2c_error ? 4 : 0);
  imu_packet.seq = imu_seq++;
  if (host_port != 0) {
    udp.beginPacket(host_ip, host_port);
    udp.write((const uint8_t *)&imu_packet, offsetof(ImuPacket, samples) + imu_packet.count * sizeof(ImuSample));
    udp.endPacket();
  }
  imu_packet.count = 0;
  i2c_error = false;
}

// ---- 主程式 -----------------------------------------------------------------
void setup() {
  Serial.begin(115200);
  for (uint8_t pin : {IN1, IN2, IN3, IN4}) pinMode(pin, OUTPUT);
  pwm_attach(ENA);
  pwm_attach(ENB);
  stop_motors();
  if (ESTOP_PIN >= 0) pinMode(ESTOP_PIN, INPUT_PULLUP);

  Wire.begin(I2C_SDA, I2C_SCL, 400000);
  while (!mpu_init()) {
    Serial.println("MPU6050 初始化失敗，1 秒後重試（檢查接線與位址 0x68）");
    delay(1000);
  }
  pinMode(MPU_INT, INPUT);
  attachInterrupt(digitalPinToInterrupt(MPU_INT), on_mpu_int, RISING);

  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);   // 省電模式會讓封包延遲到 100 ms 以上
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print("連線 WiFi");
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.printf("\nIP：%s，UDP 埠 %u\n", WiFi.localIP().toString().c_str(), UDP_PORT);
  udp.begin(UDP_PORT);
  imu_packet.count = 0;
}

void loop() {
  if (imu_ready) {
    noInterrupts();
    uint64_t t = imu_ready_us;
    imu_ready = false;
    interrupts();
    ImuSample &s = imu_packet.samples[imu_packet.count];
    if (mpu_read(s)) {
      s.t_us = t;
      if (++imu_packet.count == IMU_BATCH) send_imu_batch();
    } else {
      i2c_error = true;
    }
  }
  handle_udp();
  if (!stopped_by_watchdog && (millis() - last_cmd_ms > WATCHDOG_MS || estop_active())) {
    stop_motors();
    stopped_by_watchdog = true;
  }
  if (WiFi.status() != WL_CONNECTED) {
    stop_motors();
    stopped_by_watchdog = true;
  }
}
