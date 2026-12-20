"""實車 VIO 失效事件前後的時序（只讀 bag 與 vio_guard.log，不改任何輸入）。

用法（要 ROS 環境的 pixi，bag 是 MCAP）：
  pixi run python report_evidence/tools/failure_case_series.py <run 資料夾名稱>... [--pre 6 --post 10]
  事件清單來自 report_evidence/failure_analysis/vio_guard_events_all_runs.csv（先執行 tools/extract_real_events.py）。

比值（floor_over_cmd、vio_over_floor）只在分母 ≥ 0.05 m/s 時輸出；stop_latency_s 只在事件前 1.5 s 內 /cmd_vel 有非零指令時輸出（否則本來就是停的）。
每個事件輸出到 failure_analysis/cases/<run>/<HHMMSS>_<事件>/：
  series.csv      10 Hz 網格上的各路速度（取該時刻之前最後一筆，不內插）：
                  cmd_in_vx（vio_guard 比對的指令：導航時 /cmd_vel_safe，建圖遙控或自動駕駛時 /cmd_vel_teleop，依時間合併）、cmd_safe_vx（Nav2 經 Collision Monitor 後的指令）、cmd_teleop_vx、cmd_out_vx（vio_guard 送給 ESP32 的 /cmd_vel）、
                  vio_speed（/slam/odom 的 |twist.linear|，vio_guard 用的定義）、floor_speed（/wheel/odom 的 twist.linear.x，地板視覺里程）、
                  mean_vio_1p5、mean_cmd_1p5、diff_1p5（和 vio_guard 的 SpeedMismatchDetector 同樣的 1.5 s 視窗平均，門檻 0.15 m/s）
  guard_log.txt   事件前後 15 s 的 vio_guard.log 原文
  frame.jpg       事件發生前最後一張相機畫面（縮小到 320×240）
  plot.png        速度曲線
  meta.json       事件資訊與數字
並彙整成 failure_analysis/cases_summary.csv。
時間 t = 0 是 vio_guard.log 記下判定失效的那一刻（系統時鐘）；bag 的時間是主機收到訊息的時間，兩者同一台電腦同一個時鐘。
"""
import argparse
import bisect
import csv
import json
import math
import os
import sys
from collections import defaultdict

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rosbag2_py
from matplotlib import font_manager
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RD = os.path.join(ROOT, "report_evidence")
KINDS = {"speed_mismatch", "output_lost", "scale_collapse", "stall", "sensor_stale_stop", "startup_gap"}
TOPICS = {"/cmd_vel_safe": "cmd_safe", "/cmd_vel_teleop": "cmd_teleop", "/cmd_vel": "cmd_out", "/slam/odom": "vio", "/wheel/odom": "floor"}
IMG = "/camera/image_raw"

for fp in ("Noto Sans CJK TC", "Noto Sans CJK JP", "Noto Sans CJK SC"):
    if any(f.name == fp for f in font_manager.fontManager.ttflist):
        matplotlib.rcParams["font.sans-serif"] = [fp]
        break
matplotlib.rcParams["axes.unicode_minus"] = False


def hold(ts, vs, t):
    i = bisect.bisect_right(ts, t) - 1
    return vs[i] if i >= 0 else float("nan")


def window_mean(ts, vs, t, w=1.5):
    lo, hi = bisect.bisect_left(ts, t - w), bisect.bisect_right(ts, t)
    seg = vs[lo:hi]
    return (sum(seg) / len(seg)) if seg else float("nan")


def read_bag(bag: str, t_lo: float, t_hi: float, frame_times: list[float]):
    """回傳 {key: (ts, values)}，以及每個 frame_time 之前最後一張影像（BGR numpy）。"""
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=bag, storage_id="mcap"), rosbag2_py.ConverterOptions("cdr", "cdr"))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    use = [t for t in list(TOPICS) + [IMG] if t in types]
    r.set_filter(rosbag2_py.StorageFilter(topics=use))
    cls = {t: get_message(types[t]) for t in use if t != IMG}
    img_cls = get_message(types[IMG]) if IMG in types else None
    data = defaultdict(lambda: ([], []))
    frames = {}
    last_img, pending = None, sorted(frame_times)
    while r.has_next():
        topic, raw, t_ns = r.read_next()
        t = t_ns * 1e-9
        if topic == IMG:
            while pending and t > pending[0]:          # 這張已經晚於事件時刻：事件用上一張
                frames[pending.pop(0)] = last_img
            last_img = (t, raw)
            continue
        if not (t_lo <= t <= t_hi):
            if t > t_hi and not pending:
                break
            continue
        m = deserialize_message(raw, cls[topic])
        key = TOPICS[topic]
        if key in ("vio",):
            v = m.twist.twist.linear
            val = math.hypot(v.x, v.y)
        elif key == "floor":
            val = m.twist.linear.x if hasattr(m, "twist") and hasattr(m.twist, "linear") else m.twist.twist.linear.x
        else:
            val = m.linear.x
        data[key][0].append(t)
        data[key][1].append(val)
        if key == "cmd_out":
            data["cmd_out_w"][0].append(t)
            data["cmd_out_w"][1].append(m.angular.z)
    while pending:
        frames[pending.pop(0)] = last_img
    out = {}
    for t_e, v in frames.items():
        if v is None or img_cls is None:
            out[t_e] = None
            continue
        t_img, raw = v
        m = deserialize_message(raw, img_cls)
        a = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, -1)
        if m.encoding == "rgb8":
            a = a[:, :, ::-1]
        out[t_e] = (t_img, np.ascontiguousarray(a))
    return data, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--pre", type=float, default=6.0)
    ap.add_argument("--post", type=float, default=10.0)
    a = ap.parse_args()
    evs = [e for e in csv.DictReader(open(os.path.join(RD, "failure_analysis", "vio_guard_events_all_runs.csv"), encoding="utf-8"))
           if e["replay"] == "False" and e["event"] in KINDS]
    summary = []
    for run in a.runs:
        mine = [e for e in evs if e["run"] == run]
        bag = os.path.join(ROOT, "outputs", "real", run, "bag")
        if not mine or not os.path.isdir(bag):
            print(f"跳過 {run}：沒有事件或沒有 bag")
            continue
        times = [float(e["epoch_s"]) for e in mine]
        data, frames = read_bag(bag, min(times) - a.pre - 2, max(times) + a.post + 2, times)
        guard_lines = open(os.path.join(ROOT, "outputs", "real", run, "vio_guard.log"), errors="ignore").read().splitlines()
        for e in mine:
            t_e = float(e["epoch_s"])
            tag = f"{e['local_time'][11:].replace(':', '')}_{e['event']}"
            od = os.path.join(RD, "failure_analysis", "cases", run, tag)
            os.makedirs(od, exist_ok=True)
            series = {k: data[k] for k in ("cmd_safe", "cmd_teleop", "cmd_out", "vio", "floor") if k in data}
            # cmd_in：vio_guard 實際拿來比對的指令（導航時是 /cmd_vel_safe，建圖遙控或自動駕駛時是 /cmd_vel_teleop；兩者依時間合併）
            merged = sorted(list(zip(*series.get("cmd_safe", ([], [])))) + list(zip(*series.get("cmd_teleop", ([], [])))))
            series["cmd_in"] = ([x[0] for x in merged], [x[1] for x in merged])
            vio_t, vio_v = series.get("vio", ([], []))
            cs_t, cs_v = series.get("cmd_safe", ([], []))
            ct_t, ct_v = series.get("cmd_teleop", ([], []))
            grid = [round(-a.pre + 0.1 * i, 1) for i in range(int((a.pre + a.post) / 0.1) + 1)]
            rows = []
            for g in grid:
                t = t_e + g
                ci_t, ci_v = series["cmd_in"]
                mv = window_mean(vio_t, vio_v, t)
                mc = window_mean(ci_t, [abs(x) for x in ci_v], t)
                rows.append(dict(t_rel_s=g,
                                 cmd_in_vx=hold(ci_t, ci_v, t),
                                 cmd_safe_vx=hold(cs_t, cs_v, t), cmd_teleop_vx=hold(ct_t, ct_v, t),
                                 cmd_out_vx=hold(*series["cmd_out"], t) if "cmd_out" in series else float("nan"),
                                 vio_speed=hold(vio_t, vio_v, t),
                                 floor_speed=hold(*series["floor"], t) if "floor" in series else float("nan"),
                                 mean_vio_1p5=mv, mean_cmd_1p5=mc, diff_1p5=mv - mc))
            with open(os.path.join(od, "series.csv"), "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                for r in rows:
                    w.writerow({k: (round(v, 4) if isinstance(v, float) and not math.isnan(v) else ("" if isinstance(v, float) else v)) for k, v in r.items()})
            lo, hi = t_e - 15, t_e + 15
            gl = [l for l in guard_lines if l.startswith("[") and "] [vio_guard]" in l
                  and lo <= float(l.split("] [")[1]) <= hi]
            open(os.path.join(od, "guard_log.txt"), "w", encoding="utf-8").write("\n".join(gl) + "\n")
            # 數字
            pre = [r for r in rows if -1.5 <= r["t_rel_s"] <= 0]
            fl_pre = [r["floor_speed"] for r in pre if not math.isnan(r["floor_speed"])]
            cmd_pre = [abs(r["cmd_in_vx"]) for r in pre if not math.isnan(r["cmd_in_vx"])]
            vio_pre = [r["vio_speed"] for r in pre if not math.isnan(r["vio_speed"])]
            out_t, out_v = series.get("cmd_out", ([], []))
            ow_t, ow_v = data["cmd_out_w"] if "cmd_out_w" in data else ([], [])
            stop_t = None
            for t, v in zip(out_t, out_v):
                if t >= t_e and abs(v) < 1e-3:
                    j = bisect.bisect_right(ow_t, t) - 1
                    if j < 0 or abs(ow_v[j]) < 1e-3:
                        stop_t = t
                        break
            reanch = [float(l.split("] [")[1]) for l in guard_lines if "已重新錨定" in l and float(l.split("] [")[1]) > t_e]
            mean = lambda x: round(sum(x) / len(x), 3) if x else None
            MIN_V = 0.05   # 分母（指令或地板車速）小於這個值時比值沒有意義，不輸出
            out_moving = any(abs(v) > 1e-3 for t, v in zip(out_t, out_v) if t_e - 1.5 <= t <= t_e) or \
                any(abs(v) > 1e-3 for t, v in zip(ow_t, ow_v) if t_e - 1.5 <= t <= t_e)
            meta = dict(run=run, event=e["event"], epoch_s=t_e, local_time=e["local_time"], message=e["message"],
                        bag=os.path.relpath(bag, ROOT), window_s=[-a.pre, a.post],
                        mean_cmd_in_abs_1p5s=mean(cmd_pre), mean_vio_speed_1p5s=mean(vio_pre), mean_floor_speed_1p5s=mean(fl_pre),
                        floor_over_cmd=(round(mean(fl_pre) / mean(cmd_pre), 2) if fl_pre and cmd_pre and mean(cmd_pre) >= MIN_V and mean(fl_pre) >= 0 else None),
                        vio_over_floor=(round(mean(vio_pre) / mean(fl_pre), 2) if fl_pre and vio_pre and mean(fl_pre) >= MIN_V else None),
                        cmd_out_moving_before_event=out_moving,
                        stop_latency_s=(round(stop_t - t_e, 2) if stop_t and out_moving else None),
                        reanchored_after_s=(round(min(reanch) - t_e, 1) if reanch else None),
                        has_floor_odom="floor" in series, has_cmd_in=bool(series["cmd_in"][0]))
            json.dump(meta, open(os.path.join(od, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            fr = frames.get(t_e)
            if fr is not None:
                cv2.imwrite(os.path.join(od, "frame.jpg"), cv2.resize(fr[1], (320, 240)), [cv2.IMWRITE_JPEG_QUALITY, 70])
                meta["frame_time_before_event_s"] = round(t_e - fr[0], 2)
                json.dump(meta, open(os.path.join(od, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=110)
            g = [r["t_rel_s"] for r in rows]
            ax.plot(g, [abs(r["cmd_in_vx"]) if not math.isnan(r["cmd_in_vx"]) else np.nan for r in rows], color="#2e7d32", label="指令 |vx|（/cmd_vel_safe 或 /cmd_vel_teleop）")
            ax.plot(g, [r["vio_speed"] for r in rows], color="#c62828", label="VIO 速度（/slam/odom）")
            if "floor" in series:
                ax.plot(g, [r["floor_speed"] for r in rows], color="#1565c0", label="地板視覺里程（/wheel/odom）")
            ax.plot(g, [r["cmd_out_vx"] for r in rows], color="#757575", ls="--", lw=1, label="送到 ESP32（/cmd_vel）")
            ax.axvline(0, color="k", lw=0.8)
            ax.set_xlabel("相對判定失效時刻（s）")
            ax.set_ylabel("速度（m/s）")
            ax.set_title(f"{run[:34]}  {e['local_time'][5:]}  {e['event']}", fontsize=8)
            ax.legend(fontsize=6, loc="upper left")
            ax.grid(alpha=0.3)
            fig.tight_layout()
            fig.savefig(os.path.join(od, "plot.png"))
            plt.close(fig)
            summary.append(meta)
            print(run, tag, meta["floor_over_cmd"], meta["vio_over_floor"], meta["stop_latency_s"], meta["reanchored_after_s"])
    path = os.path.join(RD, "failure_analysis", "cases_summary.csv")
    old = []
    if os.path.exists(path):
        old = [r for r in csv.DictReader(open(path, encoding="utf-8")) if r["run"] not in a.runs]
    keys = ["run", "event", "local_time", "epoch_s", "mean_cmd_in_abs_1p5s", "mean_vio_speed_1p5s", "mean_floor_speed_1p5s",
            "floor_over_cmd", "vio_over_floor", "cmd_out_moving_before_event", "stop_latency_s", "reanchored_after_s", "has_floor_odom", "has_cmd_in", "message", "bag"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in old + summary:
            w.writerow(r)


if __name__ == "__main__":
    sys.exit(main())
