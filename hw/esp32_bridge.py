"""ESP32 小車橋接節點：UDP ↔ ROS 2（實機用，韌體見 firmware/esp32_car/）。

- 接收 IMU 批次封包，用往返量測把 ESP32 時間戳換成主機時間，發布 /imu/data（sensor_msgs/Imu）。
- 訂閱 /cmd_vel，換算成左右輪 duty，以 cmd_rate_hz 持續送出（ESP32 超過 300 ms 沒收到就停車）。
  /cmd_vel 超過 cmd_timeout_s 沒更新就送 0。
- IMU 軸向：imu_axes 把 MPU6050 的軸換成車身軸（base_link 的 x 前、y 左、z 上），例如晶片 x 朝左、y 朝後裝時給 "-y,x,z"
  （車身 x = −晶片 y …）。之後的 OpenVINS 設定、slam_tf_bridge 都當 IMU 軸和車身對齊（和模擬一樣只差位置）。
- IMU 安裝角度（072）：晶片沒和底盤平行時，imu_rpy_deg 給換軸後的晶片座標相對 base_link 的角度（URDF rpy、度，R = Rz·Ry·Rx），
  發布前轉回車身方向：車身 = R · 換軸(晶片)。roll / pitch 用 hw/calib_imu.py tilt 靜止量重力；yaw 量不到，給 0。
- 輪速編碼器（選用，韌體 USE_ENCODERS 1、更新紀錄 060）：收到 'W' 封包（兩個後輪的累計脈衝）就用最近 wheel_window_s 秒的脈衝差算前進速度，
  發布 /wheel/odom（twist.linear.x，時間戳在視窗中點；和 tools/wheel_encoder.py 的模擬編碼器同一種算法），給 OpenVINS 的 use_wheel；
  原始累計脈衝另外發布 /wheel/ticks（JointState，position = [左, 右]），給 hw/calib_wheels.py 校正輪徑與等效輪距（062）。

封包格式（little-endian，與韌體的 struct 一致）：
  主機 → ESP32  'C' 指令：  type(c) pad(3x) seq(I) left(f) right(f)                 = 16 bytes
                'S' 同步：  type(c) pad(3x) seq(I) host_ns(Q)                       = 16 bytes
  ESP32 → 主機  'Y' 同步回覆：type(c) pad(3x) seq(I) host_ns(Q) esp_us(Q)            = 24 bytes
                'I' IMU：   type(c) count(B) flags(B) pad(x) seq(I)（8 bytes）+ count × (t_us(Q) ax ay az gx gy gz(6h))（各 20 bytes）
                'W' 輪速：  type(c) pad(3x) seq(I) t_us(Q) left(i) right(i)                = 24 bytes（累計脈衝，前進為正）

用法：pixi run python hw/esp32_bridge.py --ros-args -p esp32_ip:=192.168.x.x
"""

from __future__ import annotations

import math
import socket
import struct
import threading
import time
from collections import deque

CMD = struct.Struct("<c3xIff")
SYNC_REQ = struct.Struct("<c3xIQ")
SYNC_REPLY = struct.Struct("<c3xIQQ")
IMU_HEADER = struct.Struct("<cBBxI")
IMU_SAMPLE = struct.Struct("<Q6h")
WHEEL = struct.Struct("<c3xIQii")

ACCEL_LSB_PER_G = 8192.0        # ±4 g
GYRO_LSB_PER_DPS = 65.5         # ±500 °/s
GRAVITY = 9.80665
FLAG_NAMES = {1: "watchdog 停車", 2: "急停", 4: "I2C 錯誤", 8: "MPU6050 重新初始化"}   # 8：韌體偵測到 IMU 停了、自己重新初始化（070）


def parse_imu_packet(data: bytes) -> tuple[int, int, list[tuple[int, tuple[float, float, float], tuple[float, float, float]]]]:
    """回傳 (seq, flags, [(t_us, accel m/s², gyro rad/s), ...])。"""
    _, count, flags, seq = IMU_HEADER.unpack_from(data, 0)
    if len(data) != IMU_HEADER.size + count * IMU_SAMPLE.size:
        raise ValueError(f"IMU 封包長度 {len(data)} 與筆數 {count} 不符")
    samples = []
    for k in range(count):
        t_us, ax, ay, az, gx, gy, gz = IMU_SAMPLE.unpack_from(data, IMU_HEADER.size + k * IMU_SAMPLE.size)
        a = tuple(v / ACCEL_LSB_PER_G * GRAVITY for v in (ax, ay, az))
        g = tuple(math.radians(v / GYRO_LSB_PER_DPS) for v in (gx, gy, gz))
        samples.append((t_us, a, g))
    return seq, flags, samples


def parse_axes(spec: str) -> list[tuple[int, float]]:
    """imu_axes 字串 → 每個車身軸取晶片的哪一軸、正負號。"x,y,z" 不變、"-y,x,z" 表示車身 x = −晶片 y、車身 y = 晶片 x。"""
    out = []
    for part in spec.replace(" ", "").split(","):
        sign = -1.0 if part.startswith("-") else 1.0
        axis = part.lstrip("+-")
        if axis not in ("x", "y", "z"):
            raise ValueError(f"imu_axes 只能用 x / y / z：{spec}")
        out.append(("xyz".index(axis), sign))
    if len(out) != 3 or sorted(i for i, _ in out) != [0, 1, 2]:
        raise ValueError(f"imu_axes 要剛好用到 x、y、z 各一次：{spec}")
    m = [[0.0] * 3 for _ in range(3)]
    for row, (i, sign) in enumerate(out):
        m[row][i] = sign
    det = (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
           + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))
    if det < 0:
        raise ValueError(f"imu_axes 不是右手座標（行列式 −1），檢查正負號：{spec}")
    return out


def remap(v: tuple[float, float, float], axes: list[tuple[int, float]]) -> tuple[float, float, float]:
    return tuple(sign * v[i] for i, sign in axes)


def rpy_matrix(rpy_deg) -> list[list[float]]:
    """URDF rpy（度）→ 3×3 旋轉矩陣 R = Rz(yaw)·Ry(pitch)·Rx(roll)（和 tools/frames.rot_rpy 相同，這裡不用 numpy）。"""
    r, p, y = (math.radians(float(v)) for v in rpy_deg)
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr]]


def imu_matrix(axes_spec: str, rpy_deg=(0.0, 0.0, 0.0)) -> list[list[float]]:
    """晶片軸 → 車身軸：先照 imu_axes 換軸，再轉 imu_rpy_deg（072）。"""
    perm = [[0.0] * 3 for _ in range(3)]
    for row, (i, sign) in enumerate(parse_axes(axes_spec)):
        perm[row][i] = sign
    rot = rpy_matrix(rpy_deg)
    return [[sum(rot[r][k] * perm[k][c] for k in range(3)) for c in range(3)] for r in range(3)]


def apply(m: list[list[float]], v) -> tuple[float, float, float]:
    return tuple(m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2] for r in range(3))


class TickSpeed:
    """累計脈衝 → 前進速度（左右平均），用最近 window_s 秒的脈衝差，時間戳放在視窗中點，每 period_s 最多一筆。
    和 tools/wheel_encoder.py 的模擬編碼器同一種算法（模擬驗證過的設定：1320 脈衝/圈、視窗 0.1 s，更新紀錄 058）。"""

    def __init__(self, counts_per_rev: int, radius_m: float, window_s: float = 0.1, period_s: float = 0.02):
        self.cpr, self.radius, self.window, self.period = counts_per_rev, radius_m, window_s, period_s
        self.history: deque[tuple[float, int, int]] = deque()
        self.last_out = -math.inf

    def add(self, t: float, left: int, right: int) -> tuple[float, float] | None:
        if self.history and t <= self.history[-1][0]:
            return None
        self.history.append((t, left, right))
        while len(self.history) > 2 and self.history[1][0] <= t - self.window:
            self.history.popleft()
        t0, l0, r0 = self.history[0]
        if t - self.last_out < self.period or t - t0 < 0.5 * self.window:
            return None
        self.last_out = t
        speed = 0.5 * ((left - l0) + (right - r0)) * 2 * math.pi / self.cpr * self.radius / (t - t0)
        return 0.5 * (t0 + t), speed


def wheel_duties(v: float, w: float, track_width: float, max_wheel_speed: float, min_duty: float) -> tuple[float, float]:
    """差速運動學 → 左右輪 duty（-1..1）。沒有編碼器，duty 與輪速視為線性；
    min_duty 補償馬達靜摩擦（太小的 duty 輪子不會轉），指令接近 0 時直接給 0。"""
    out = []
    for speed in (v - w * track_width / 2, v + w * track_width / 2):
        d = max(-1.0, min(1.0, speed / max_wheel_speed))
        if abs(d) < 0.01:
            out.append(0.0)
        else:
            out.append(math.copysign(min_duty + (1.0 - min_duty) * abs(d), d))
    return out[0], out[1]


class StallBoost:
    """推不動時短暫加大 duty（127）。12-14 實車在指令 0.10 m/s（duty 約 0.83）時車速 0、VIO 因此被判失效。

    有移動指令、但地板里程 / 編碼器和陀螺儀都顯示車沒動超過 wait_s，boost 在 ramp_s 內由 0 升到 1（1 = duty 全開）。
    車一動就歸零。boost 最多持續 max_s；連續 max_tries 次推不動就停用，直到車真的動了（頂到障礙物時不一直硬推）。
    前進指令但速度來源沒有資料（None）時不加力。門檻與時間是初值，沒有量測依據。
    """

    def __init__(self, wait_s: float = 0.5, ramp_s: float = 0.6, max_s: float = 1.5, max_tries: int = 3,
                 min_v: float = 0.03, min_w: float = 0.2, moving_v: float = 0.02, moving_w: float = 0.1):
        self.wait_s, self.ramp_s, self.max_s, self.max_tries = wait_s, ramp_s, max_s, max_tries
        self.min_v, self.min_w, self.moving_v, self.moving_w = min_v, min_w, moving_v, moving_w
        self.still_t: float | None = None   # 這次「有指令但沒動」從什麼時候開始
        self.tries = 0                      # 連續沒推動的加力次數
        self.boosting = False

    def update(self, v: float, w: float, v_meas: float | None, w_meas: float | None, now: float) -> float:
        commanded = abs(v) >= self.min_v or abs(w) >= self.min_w
        moving = (v_meas is not None and abs(v_meas) >= self.moving_v) or \
                 (w_meas is not None and abs(w_meas) >= self.moving_w)
        unknown = w_meas is None or (abs(v) >= self.min_v and v_meas is None)
        if moving:
            self.tries = 0
        if not commanded or moving or unknown:
            if self.boosting and not moving:
                self.tries += 1
            self.still_t, self.boosting = None, False
            return 0.0
        if self.still_t is None:
            self.still_t = now
        t = now - self.still_t - self.wait_s
        if t < 0 or self.tries >= self.max_tries:
            return 0.0
        if t > self.max_s:                  # 這次沒推動：重新等 wait_s 再試
            self.tries += 1
            self.still_t, self.boosting = now, False
            return 0.0
        self.boosting = True
        return min(1.0, t / self.ramp_s)


def boost_duty(duty: float, boost: float) -> float:
    """把非零的 duty 往全開推 boost（0..1）的比例，保留方向。"""
    if duty == 0.0:
        return 0.0
    return math.copysign(abs(duty) + (1.0 - abs(duty)) * boost, duty)


class YawFeedback:
    """轉速回授（073）：前進 / 倒退時用陀螺儀 z 修正角速度指令，讓直走真的直（不加編碼器、不改馬達參數）。

    w_out = w + kp·e + ki·∫e，e = w − w_meas（w_meas 是扣掉零點、平均 avg_s 秒的陀螺儀 z）。
    只在 |v| ≥ min_v 時作用：原地轉時馬達 duty 下限讓實際轉速遠大於指令（指令 0.19、實際 0.62 rad/s），回授會一直飽和。
    積分只在接近直走（|w| < straight_w）時累積（轉彎時實際轉速和指令差很多，會把積分灌滿），
    停車時保留（偏轉是車子本身的特性，下一段直接用學到的修正），前進和倒退各一個。
    停著（指令為 0）超過 still_s 秒時更新陀螺儀零點。2026-11-20 直走時車頭往左偏 +0.48–0.59°/s（11-18 是 +0.01°/s）；
    第一版停車就把積分清掉，走走停停時每段都從 0 累積、修正量追不上（space_s2b 直走平均修正 −0.057、仍偏 +0.0099 rad/s）。
    轉彎（含原地轉）結束後 settle_s 秒內不修正也不累積（074）：2026-11-24 自動駕駛原地轉（實際約 65°/s）一改成直走，
    平均窗裡還是轉彎時的轉速，P 項往反方向修，頭 0.25 s 陀螺儀 −18 – −32°/s（倒轉約 5–8°，看起來像「轉過頭再轉回去」）。
    """

    def __init__(self, kp: float = 0.8, ki: float = 3.0, int_max: float = 0.3, min_v: float = 0.05,
                 avg_s: float = 0.2, still_s: float = 1.0, bias: float = 0.0, straight_w: float = 0.05,
                 settle_s: float = 0.4):
        self.kp, self.ki, self.int_max, self.min_v, self.avg_s, self.still_s = kp, ki, int_max, min_v, avg_s, still_s
        self.straight_w, self.settle_s = straight_w, settle_s
        self.turn_t = -1e9      # 最後一次有轉彎指令的時間
        self.integ_fwd = self.integ_rev = 0.0
        self.bias, self.bias_ready = bias, False
        self.gyro: deque[tuple[float, float]] = deque()
        self.lock = threading.Lock()   # add_gyro 在收封包的執行緒、command 在送指令的計時器
        self.t_last: float | None = None
        self.zero_since: float | None = None

    def add_gyro(self, t: float, gz: float) -> None:
        with self.lock:
            self.gyro.append((t, gz))
            while self.gyro and t - self.gyro[0][0] > max(self.avg_s, self.still_s):
                self.gyro.popleft()

    def measured(self, now: float, span: float) -> float | None:
        with self.lock:
            vals = [g for t, g in self.gyro if now - t <= span]
        return sum(vals) / len(vals) if len(vals) >= 5 else None

    def command(self, v: float, w: float, now: float) -> float:
        dt = 0.0 if self.t_last is None else min(now - self.t_last, 0.2)
        self.t_last = now
        if abs(v) < 0.01 and abs(w) < 0.01:          # 停著：更新零點
            self.zero_since = self.zero_since if self.zero_since is not None else now
            if now - self.zero_since >= self.still_s:
                g = self.measured(now, self.still_s)
                if g is not None:   # 第一次停穩直接用（陀螺儀零點約 −0.012 rad/s，從 0 慢慢收斂會先修錯方向）
                    self.bias = g if not self.bias_ready else 0.98 * self.bias + 0.02 * g
                    self.bias_ready = True
        else:
            self.zero_since = None
        if abs(w) >= self.straight_w:
            self.turn_t = now
        if abs(v) < self.min_v:
            return w
        if abs(w) < self.straight_w and now - self.turn_t < self.settle_s:
            return w                                   # 剛轉完彎：殘留的轉速不是偏移
        g = self.measured(now, self.avg_s)
        if g is None:
            return w
        e = w - (g - self.bias)
        integ = self.integ_fwd if v > 0 else self.integ_rev
        if abs(w) < self.straight_w:
            integ = max(-self.int_max, min(self.int_max, integ + e * dt))
            if v > 0:
                self.integ_fwd = integ
            else:
                self.integ_rev = integ
        return w + self.kp * e + self.ki * integ

    @property
    def integ(self) -> float:
        return self.integ_fwd


class PingSync:
    """主機發起的往返量測，估計 host_time − esp_time（秒）。取視窗內往返最短的樣本。
    視窗短（10 s）是為了限制晶振漂移的影響（ESP32 約 ±20 ppm，10 s 內 < 0.2 ms）。"""

    def __init__(self, window_s: float = 10.0):
        self.window_s = window_s
        self.samples: deque[tuple[float, float, float]] = deque()   # (收到時間, rtt, offset)

    def add(self, host_send_s: float, host_recv_s: float, esp_s: float) -> None:
        rtt = host_recv_s - host_send_s
        if rtt < 0:
            return
        self.samples.append((host_recv_s, rtt, (host_send_s + host_recv_s) / 2 - esp_s))
        while self.samples and host_recv_s - self.samples[0][0] > self.window_s:
            self.samples.popleft()

    @property
    def ready(self) -> bool:
        return bool(self.samples)

    @property
    def offset(self) -> float:
        return min(self.samples, key=lambda s: s[1])[2]

    @property
    def min_rtt(self) -> float:
        return min(s[1] for s in self.samples)

    def to_host(self, esp_s: float) -> float:
        return esp_s + self.offset


def main() -> int:
    import rclpy
    from geometry_msgs.msg import Twist
    from rclpy.node import Node
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Imu, JointState

    from phone.phone_bridge import ros_stamp

    class Esp32Bridge(Node):
        def __init__(self) -> None:
            super().__init__("esp32_bridge")
            p = self.declare_parameter
            p("esp32_ip", "")
            p("esp32_port", 9870)
            p("local_port", 9871)
            p("imu_frame", "imu_link")
            p("track_width", 0.20)        # 左右輪距（m），實測後填入
            p("max_wheel_speed", 0.50)    # duty = 1 時的輪速（m/s），實測後填入
            p("min_duty", 0.25)           # 輪子剛好開始轉的 duty，實測後填入
            p("cmd_rate_hz", 20.0)
            p("cmd_timeout_s", 0.5)
            p("sync_rate_hz", 10.0)
            p("imu_axes", "x,y,z")        # MPU6050 晶片軸 → 車身軸（見檔頭），照實際安裝方向填
            p("imu_rpy_deg", [0.0, 0.0, 0.0])   # 換軸後晶片相對車身的安裝角度（見檔頭，072）；car.yaml 的 imu.rpy_in_base_deg
            p("yaw_feedback", True)       # 前進時用陀螺儀修正角速度，讓直走真的直（073，YawFeedback）
            p("stall_boost", False)       # 推不動時短暫加大 duty（127，StallBoost）；要有 /wheel/odom（地板里程或編碼器）
            p("yaw_kp", 0.8)
            p("yaw_ki", 3.0)
            p("wheel_radius", 0.0325)     # 後輪半徑（m），沒量過的初值，實測後填入
            p("counts_per_rev", 1320)     # 輪子轉一圈的脈衝數（每圈脈衝 × 減速比 × 4 倍頻；1320 是模擬用的值），照買到的馬達填
            p("wheel_window_s", 0.1)
            g = lambda n: self.get_parameter(n).value
            if not g("esp32_ip"):
                raise SystemExit("需要 -p esp32_ip:=<ESP32 的 IP>（韌體開機時會從序列埠印出）")
            self.esp = (g("esp32_ip"), g("esp32_port"))
            self.frame = g("imu_frame")
            self.imu_m = imu_matrix(g("imu_axes"), list(g("imu_rpy_deg")))
            if any(abs(float(v)) > 0 for v in g("imu_rpy_deg")):
                self.get_logger().info(f"IMU 安裝角度補償 rpy {list(g('imu_rpy_deg'))}°")
            self.ticks = TickSpeed(int(g("counts_per_rev")), float(g("wheel_radius")), float(g("wheel_window_s")))
            self.kin = (g("track_width"), g("max_wheel_speed"), g("min_duty"))
            self.yaw = YawFeedback(g("yaw_kp"), g("yaw_ki")) if g("yaw_feedback") else None
            self.yaw_log = {"n": 0, "corr": 0.0}
            self.cmd_timeout = g("cmd_timeout_s")
            self.boost = StallBoost() if g("stall_boost") else None
            self.boosting = False
            self.odom_v: tuple[float, float] | None = None   # (收到時間, 前進速度)
            self.gyro_z: deque[tuple[float, float]] = deque(maxlen=60)   # 約 0.3 s（200 Hz）
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.bind(("0.0.0.0", g("local_port")))
            self.sock.settimeout(0.2)
            self.sync = PingSync()
            self.pending: dict[int, float] = {}
            self.seq = 0
            self.cmd = (0.0, 0.0)
            self.cmd_time = 0.0
            self.last_imu_seq = None
            self.stats = {"imu": 0, "lost_packets": 0, "flags": 0, "imu_reinit": 0}
            self.imu_pub = self.create_publisher(Imu, "/imu/data", 200)
            self.wheel_pub = self.create_publisher(Odometry, "/wheel/odom", 20)
            self.ticks_pub = self.create_publisher(JointState, "/wheel/ticks", 20)   # 原始累計脈衝，給 hw/calib_wheels.py（062）
            self.create_subscription(Twist, "/cmd_vel", self.on_cmd, 10)
            if self.boost is not None:
                self.create_subscription(Odometry, "/wheel/odom", self.on_odom, 20)
                self.get_logger().info("推不動時短暫加大 duty：開（需要 /wheel/odom）")
            self.create_timer(1.0 / g("cmd_rate_hz"), self.send_cmd)
            self.create_timer(1.0 / g("sync_rate_hz"), self.send_sync)
            self.create_timer(5.0, self.report)
            threading.Thread(target=self.receive_loop, daemon=True).start()

        def next_seq(self) -> int:
            self.seq = (self.seq + 1) & 0xFFFFFFFF
            return self.seq

        def on_cmd(self, msg: Twist) -> None:
            self.cmd = (msg.linear.x, msg.angular.z)
            self.cmd_time = time.monotonic()

        def on_odom(self, msg: Odometry) -> None:
            self.odom_v = (time.monotonic(), msg.twist.twist.linear.x)

        def stall_boost(self, v: float, w: float) -> float:
            now = time.monotonic()
            v_meas = self.odom_v[1] if self.odom_v and now - self.odom_v[0] < 0.5 else None
            recent = [g for t, g in list(self.gyro_z) if now - t < 0.3]
            bias = self.yaw.bias if self.yaw is not None else 0.0
            w_meas = sum(recent) / len(recent) - bias if len(recent) >= 5 else None
            k = self.boost.update(v, w, v_meas, w_meas, now)
            if (k > 0) != self.boosting:
                self.boosting = k > 0
                if self.boosting:
                    self.get_logger().warn(f"推不動（指令 v={v:.2f} w={w:.2f}）：加大 duty")
                else:
                    self.get_logger().info(f"停止加力（連續沒推動 {self.boost.tries} 次）")
            return k

        def send_cmd(self) -> None:
            v, w = self.cmd if time.monotonic() - self.cmd_time < self.cmd_timeout else (0.0, 0.0)
            v_cmd, w_cmd = v, w
            if self.yaw is not None:
                w_out = self.yaw.command(v, w, time.monotonic())
                if w_out != w:
                    self.yaw_log["n"] += 1
                    self.yaw_log["corr"] += w_out - w
                w = w_out
            left, right = wheel_duties(v, w, *self.kin)
            if self.boost is not None:
                k = self.stall_boost(v_cmd, w_cmd)
                left, right = boost_duty(left, k), boost_duty(right, k)
            self.sock.sendto(CMD.pack(b"C", self.next_seq(), left, right), self.esp)

        def send_sync(self) -> None:
            seq = self.next_seq()
            now = time.time()
            self.pending[seq] = now
            for old in [s for s, t in self.pending.items() if now - t > 2.0]:
                del self.pending[old]
            self.sock.sendto(SYNC_REQ.pack(b"S", seq, time.time_ns()), self.esp)

        def receive_loop(self) -> None:
            while rclpy.ok():
                try:
                    data, addr = self.sock.recvfrom(2048)
                except socket.timeout:
                    continue
                if addr[0] != self.esp[0]:   # 只收 esp32_ip 的封包：另一台 ESP32（或實車開著時跑假 ESP32）也會送到這個埠（072）
                    continue
                recv = time.time()
                if data[:1] == b"Y" and len(data) == SYNC_REPLY.size:
                    _, seq, _, esp_us = SYNC_REPLY.unpack(data)
                    sent = self.pending.pop(seq, None)
                    if sent is not None:
                        self.sync.add(sent, recv, esp_us * 1e-6)
                elif data[:1] == b"I" and self.sync.ready:
                    self.publish_imu(data)
                elif data[:1] == b"W" and len(data) == WHEEL.size and self.sync.ready:
                    self.publish_wheel(data)

        def publish_wheel(self, data: bytes) -> None:
            _, _, t_us, left, right = WHEEL.unpack(data)
            t_host = self.sync.to_host(t_us * 1e-6)
            raw = JointState()
            raw.header.stamp = ros_stamp(t_host)
            raw.name, raw.position = ["rear_left", "rear_right"], [float(left), float(right)]
            self.ticks_pub.publish(raw)
            out = self.ticks.add(t_host, left, right)
            if out is None:
                return
            msg = Odometry()
            msg.header.stamp = ros_stamp(out[0])
            msg.header.frame_id, msg.child_frame_id = "odom", "base_link"
            msg.twist.twist.linear.x = out[1]
            self.wheel_pub.publish(msg)
            self.stats["wheel"] = self.stats.get("wheel", 0) + 1

        def publish_imu(self, data: bytes) -> None:
            seq, flags, samples = parse_imu_packet(data)
            if self.last_imu_seq is not None and seq != (self.last_imu_seq + 1) & 0xFFFFFFFF:
                self.stats["lost_packets"] += 1
            self.last_imu_seq = seq
            if flags & 6:
                self.stats["flags"] += 1
            if flags & 8:
                self.stats["imu_reinit"] += 1
            for t_us, a, w in samples:
                msg = Imu()
                msg.header.stamp = ros_stamp(self.sync.to_host(t_us * 1e-6))
                msg.header.frame_id = self.frame
                msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z = apply(self.imu_m, a)
                msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z = apply(self.imu_m, w)
                if self.boost is not None:
                    self.gyro_z.append((time.monotonic(), msg.angular_velocity.z))
                if self.yaw is not None:
                    self.yaw.add_gyro(time.monotonic(), msg.angular_velocity.z)
                msg.orientation_covariance[0] = -1.0   # 不提供姿態
                self.imu_pub.publish(msg)
                self.stats["imu"] += 1

        def report(self) -> None:
            if not self.sync.ready:
                self.get_logger().warn(f"還沒收到 ESP32 的同步回覆（{self.esp[0]}:{self.esp[1]}）")
                return
            wheel = f"、輪速 {self.stats['wheel'] / 5.0:.0f} Hz" if self.stats.get("wheel") else ""
            yaw = ""
            if self.yaw is not None and self.yaw_log["n"]:
                yaw = f"、轉速回授平均修正 {self.yaw_log['corr'] / self.yaw_log['n']:+.3f} rad/s（{self.yaw_log['n']} 次）、積分（前進）{self.yaw.integ_fwd:+.3f}、陀螺儀零點 {self.yaw.bias:+.4f}"
            self.yaw_log = {"n": 0, "corr": 0.0}
            self.get_logger().info(f"IMU {self.stats['imu'] / 5.0:.0f} Hz、遺失封包 {self.stats['lost_packets']}、"
                                   f"異常旗標 {self.stats['flags']}、最短往返 {self.sync.min_rtt * 1e3:.1f} ms{wheel}{yaw}")
            if self.stats["imu"] == 0:
                self.get_logger().warn("5 秒沒有 IMU 資料：MPU6050 停了（舊韌體不會自己恢復，按 ESP32 的 EN 重開；新韌體 100 ms 內會重新初始化）")
            elif self.stats["imu_reinit"]:
                self.get_logger().warn("韌體剛重新初始化過 MPU6050（IMU 停過）：檢查 MPU6050 的 VCC / GND / SDA / SCL / INT 接線")
            self.stats = {"imu": 0, "lost_packets": 0, "flags": 0, "imu_reinit": 0}

    rclpy.init()
    node = Esp32Bridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # 離開前送一次 0，不等 watchdog
        node.sock.sendto(CMD.pack(b"C", node.next_seq(), 0.0, 0.0), node.esp)
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    raise SystemExit(main())
