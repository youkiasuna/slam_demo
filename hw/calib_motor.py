"""馬達與運動學校正（更新紀錄 062）：直接用 UDP 指揮 ESP32（不需要 ROS），量 esp32_bridge 換算 duty 要的三個參數。

  min_duty         原地轉時輪子剛好轉得動的 duty（陀螺儀 |ω| > 0.2 rad/s）
  max_wheel_speed  duty 1 時的輪速：直線開一段，有編碼器用脈衝算，沒有就停下來請你量距離輸入
  track_width      等效輪距：同一個 duty 原地轉，ω = 2 · 輪速 / 等效輪距（可能和捲尺量的輪距不同）

esp32_bridge 的模型：duty = min_duty + (1 − min_duty) · |輪速| / max_wheel_speed、左右輪速 = v ∓ ω · track_width / 2。
校正完 /cmd_vel 給的速度與轉速才會接近實際。

安全：車子放地上、四周 1 m 淨空（直線段要前方 --straight-s 秒的距離，約 1–1.5 m）；隨時 Ctrl+C，會連送停車。
指令每 50 ms 送一次，ESP32 超過 300 ms 沒收到會自己停。

  pixi run python hw/calib_motor.py --ip <ESP32 IP> [--write]
  pixi run python hw/calib_motor.py --ip 127.0.0.1 --no-prompt-distance   # 假 ESP32（hw/fake_esp32.py --wheels ...）
"""

from __future__ import annotations

import argparse
import json
import math
import socket
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hw.esp32_bridge import CMD, WHEEL, parse_axes, remap  # noqa: E402
from hw.esp32_selftest import Link  # noqa: E402

SPIN_MOVING = 0.2          # rad/s：算「轉得動」
DEADBAND_STEP = 0.025


class MotorLink(Link):
    """多收輪速封包；IMU 換成車身軸向，記下每筆的主機時間。"""

    def __init__(self, ip: str, port: int, local_port: int, axes: str):
        super().__init__(ip, port, local_port)
        self.axes = parse_axes(axes)
        self.gyro: list[tuple[float, float]] = []       # (主機時間, 車身 ω_z)
        self.wheel: list[tuple[float, int, int]] = []   # (主機時間, 左, 右)

    def drive(self, left: float, right: float, seconds: float) -> None:
        n0 = len(self.imu_packets)
        self.pump(seconds, cmd=(left, right))
        now = time.time()
        for _, _, samples in self.imu_packets[n0:]:
            for t_us, _, g in samples:
                t = self.sync.to_host(t_us * 1e-6) if self.sync.ready else now
                self.gyro.append((t, remap(g, self.axes)[2]))

    def stop(self) -> None:
        for _ in range(5):
            self.command(0.0, 0.0)
            time.sleep(0.02)

    def mean_rate(self, t0: float, t1: float) -> float:
        g = np.array([w for t, w in self.gyro if t0 <= t <= t1])
        return float(g.mean()) if len(g) else float("nan")


def install_wheel_hook(link: MotorLink) -> None:
    """Link.pump 收到非 Y / I 的封包會丟掉；包一層 recvfrom 把 'W' 留下來。"""
    sock = link.sock
    orig = sock.recvfrom

    class Hooked:
        def __getattr__(self, name):
            return getattr(sock, name)

        def recvfrom(self, n):
            data, addr = orig(n)
            if data[:1] == b"W" and len(data) == WHEEL.size:
                _, _, t_us, left, right = WHEEL.unpack(data)
                t = link.sync.to_host(t_us * 1e-6) if link.sync.ready else time.time()
                link.wheel.append((t, left, right))
            return data, addr

    link.sock = Hooked()


def wheel_speeds(link: MotorLink, t0: float, t1: float, ticks_per_m: float) -> tuple[float, float] | None:
    w = [x for x in link.wheel if t0 <= x[0] <= t1]
    if len(w) < 5:
        return None
    (ta, la, ra), (tb, lb, rb) = w[0], w[-1]
    return (lb - la) / ticks_per_m / (tb - ta), (rb - ra) / ticks_per_m / (tb - ta)


def run(link: MotorLink, car: dict, args) -> dict:
    res: dict = {"steps": {}}
    link.pump(2.0)                                    # 同步時鐘、靜止 bias
    if not link.sync.ready:
        raise RuntimeError("時鐘同步失敗（IP、埠、防火牆？）")
    t_still = time.time()
    link.drive(0.0, 0.0, 2.0)
    bias = link.mean_rate(t_still + 0.2, time.time())
    res["gyro_bias_z"] = round(bias, 5)
    has_enc = bool(link.wheel)
    res["encoders"] = has_enc

    # 1. 死區：原地轉，duty 由小到大，左右交替（車子留在原地）。轉得動之後再多掃 3 格，
    #    轉速對 duty 擬合直線、外插到 0 的 duty 當 min_duty（只取第一個轉得動的 duty 會多出門檻那一截）
    sweep, start_duty, extra = [], None, 0
    d = args.deadband_start
    while d <= args.deadband_max + 1e-9 and extra < 3:
        rates = []
        for sign in (1, -1):
            t0 = time.time()
            link.drive(-sign * d, sign * d, 0.8)
            rates.append(sign * (link.mean_rate(t0 + 0.4, time.time()) - bias))
            link.drive(0.0, 0.0, 0.3)
        sweep.append({"duty": round(d, 3), "left_turn": round(rates[0], 3), "right_turn": round(rates[1], 3)})
        if min(rates) > SPIN_MOVING:
            start_duty = d if start_duty is None else start_duty
            extra += 1
        d += DEADBAND_STEP
    res["steps"]["deadband"] = sweep
    if start_duty is None:
        last = ", ".join(f"{x['duty']}：{x['left_turn']}/{x['right_turn']}" for x in sweep[-4:])
        raise RuntimeError(f"duty 到 {args.deadband_max} 還轉不動（最後幾格 duty：左轉/右轉 rad/s = {last}）："
                           "檢查馬達電源、接線，或提高 --deadband-max")
    moving = [(x["duty"], 0.5 * (x["left_turn"] + x["right_turn"])) for x in sweep if x["duty"] >= start_duty]
    if len(moving) >= 2:
        slope, icpt = np.polyfit([m[0] for m in moving], [m[1] for m in moving], 1)
        min_duty = float(np.clip(-icpt / slope, 0.0, start_duty)) if slope > 0 else start_duty
    else:
        min_duty = start_duty
    res["spin_start_duty"] = round(start_duty, 3)
    res["min_duty_spin"] = round(min_duty, 3)

    # 2. 直線：duty --straight-duty，前進再倒退回原位
    sd = args.straight_duty
    t0 = time.time()
    link.drive(sd, sd, args.straight_s)
    t1 = time.time()
    link.stop()
    link.drive(0.0, 0.0, 0.5)
    v_meas, source = None, None
    if has_enc:
        tpm = float(car["encoder"]["counts_per_rev"]) / (2 * math.pi * float(car["wheel_radius"]))
        sp = wheel_speeds(link, t0 + 0.5, t1, tpm)          # 去掉起步 0.5 s
        if sp:
            v_meas, source = 0.5 * (sp[0] + sp[1]), "編碼器（起步後）"
            res["straight_left_right_m_s"] = [round(sp[0], 4), round(sp[1], 4)]
            res["right_left_ratio"] = round(sp[1] / sp[0], 4) if sp[0] else None
    if v_meas is None:
        if args.distance is not None:
            dist = args.distance
        elif args.prompt_distance:
            dist = float(input(f"量從出發點到現在車子的直線距離（m，duty {sd}、{args.straight_s} s）："))
        else:
            dist = None
        if dist is not None:
            v_meas, source = dist / args.straight_s, "量距離 / 時間（含起步，略偏低）"
    yaw_straight = link.mean_rate(t0 + 0.3, t1) - bias
    res["straight_yaw_rate"] = round(yaw_straight, 4)
    link.drive(-sd, -sd, args.straight_s)               # 倒退回去
    link.stop()
    link.drive(0.0, 0.0, 0.5)
    if v_meas is not None:
        max_speed = v_meas * (1 - min_duty) / (sd - min_duty)
        res["straight_speed_m_s"] = round(v_meas, 4)
        res["straight_source"] = source
        res["max_wheel_speed"] = round(max_speed, 4)
    else:
        max_speed = float(car["esp32"]["max_wheel_speed"])
        res["max_wheel_speed_note"] = "沒有量直線速度，等效輪距用 car.yaml 的 max_wheel_speed 算"

    # 3. 原地轉的轉速 → 等效輪距
    spins = []
    for duty in args.spin_duties:
        for sign in (1, -1):
            t0 = time.time()
            link.drive(-sign * duty, sign * duty, args.spin_s)
            w = sign * (link.mean_rate(t0 + 0.6, time.time()) - bias)
            link.stop()
            link.drive(0.0, 0.0, 0.4)
            v_wheel = max_speed * (duty - min_duty) / (1 - min_duty)
            spins.append({"duty": duty, "direction": "left" if sign > 0 else "right", "rate_rad_s": round(w, 3),
                          "track_effective_m": round(2 * v_wheel / w, 4) if w > 0.05 else None})
    res["steps"]["spin"] = spins
    tracks = [s["track_effective_m"] for s in spins if s["track_effective_m"]]
    if tracks:
        res["track_width"] = round(float(np.median(tracks)), 4)
        res["track_spread"] = round(float(np.ptp(tracks)), 4)
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ip", required=True)
    parser.add_argument("--port", type=int, default=9870)
    parser.add_argument("--local-port", type=int, default=9871)
    parser.add_argument("--car", type=Path, default=ROOT / "hw" / "car.yaml")
    parser.add_argument("--deadband-start", type=float, default=0.10)
    parser.add_argument("--deadband-max", type=float, default=0.70)
    parser.add_argument("--straight-duty", type=float, default=0.6)
    parser.add_argument("--straight-s", type=float, default=2.0)
    parser.add_argument("--spin-duties", type=float, nargs="+", default=[0.5, 0.75, 1.0])
    parser.add_argument("--spin-s", type=float, default=2.5)
    parser.add_argument("--distance", type=float, help="直線段的距離（m）已經量好時直接給，不再詢問")
    parser.add_argument("--no-prompt-distance", dest="prompt_distance", action="store_false",
                        help="沒有編碼器時不停下來問距離（max_wheel_speed 就不校正）")
    parser.add_argument("--yes", action="store_true", help="跳過開始前的確認")
    parser.add_argument("--write", action="store_true", help="把 min_duty、max_wheel_speed、track_width 寫回 --car")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    car = yaml.safe_load(args.car.read_text(encoding="utf-8"))
    if not args.yes:
        input("車子放地上、四周 1 m 淨空、前方約 1.5 m 可直線前進；按 Enter 開始（隨時 Ctrl+C 停車）")
    link = MotorLink(args.ip, args.port, args.local_port, car["imu"].get("axes", "x,y,z"))
    install_wheel_hook(link)
    try:
        res = run(link, car, args)
    except KeyboardInterrupt:
        link.stop()
        print("中止，已停車", file=sys.stderr)
        return 130
    except Exception:
        link.stop()
        raise
    link.stop()
    warn = []
    if abs(res.get("straight_yaw_rate", 0)) > 0.1:
        warn.append(f"直線段偏轉 {res['straight_yaw_rate']:.2f} rad/s：左右馬達不對稱（或一邊接反變慢），閉環要靠 VIO / 編碼器修")
    if res.get("track_spread", 0) > 0.15 * res.get("track_width", 1):
        warn.append("不同 duty 的等效輪距差超過 15%：轉速和 duty 不成線性（電池電壓、地面），以 duty 0.75 那組為準")
    if res["spin_start_duty"] - res["min_duty_spin"] > 0.08:
        warn.append(f"起步 duty {res['spin_start_duty']} 比外插的死區 {res['min_duty_spin']} 大很多（靜摩擦）：很慢的指令可能動不了")
    if res.get("min_duty_spin", 0) > 0.5:
        warn.append("原地轉要 duty > 0.5 才轉得動：地面摩擦大或電池不足")
    res["warnings"] = warn
    res["current_car_yaml"] = {"min_duty": car["esp32"]["min_duty"], "max_wheel_speed": car["esp32"]["max_wheel_speed"],
                               "track_width": car["track_width"]}
    print(json.dumps(res, indent=2, ensure_ascii=False))
    out = args.out or (ROOT / "outputs" / "calib" / f"motor_{time.strftime('%Y%m%d_%H%M%S')}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"結果：{out}")
    if args.write:
        updates = {"esp32.min_duty": res["min_duty_spin"]}
        if "max_wheel_speed" in res:
            updates["esp32.max_wheel_speed"] = res["max_wheel_speed"]
        if "track_width" in res:
            updates["track_width"] = res["track_width"]
        from hw.car_yaml import update_car_yaml
        update_car_yaml(args.car, updates)
        print(f"已寫入 {args.car}：{updates}（舊檔 .bak）；重跑 hw/make_car_manifest.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
