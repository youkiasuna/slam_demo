"""實車錄影離線 VIO 的評估（沒有真值，更新紀錄 074）：拿可靠的訊號當參考。

  - 轉向：每 1 s 的 VIO 航向變化 vs 陀螺儀 z 積分（MPU6050 的轉速 2026-11-20 量過，和車子實際轉動一致）→ 誤差 RMS（°）
  - 距離：VIO 平面路程 vs 指令速度累加（實際車速沒量，只當比例參考；> 3 倍或 < 0.3 倍就是尺度錯）
  - 停著：動過之後指令歸零超過 1 s 的時段，VIO 速度的中位數 / 最大值（應該接近 0；ZUPT 有沒有作用）
  - 發散：0.5 s 視窗的 VIO 平面速度 > 1 m/s（車子最快 0.25 m/s）的第一個時間
輸入：estimate.tum（run_openvins.sh 的輸出）、<run>/cmd_vel.npy（tools/hint_replay.py 存的 (t, v, w)）、
      <run>/imu_gz_acc.npy（(t, gz, ax, ay, az)，IMU header 時間）。

  python tools/eval_real_vio.py --est <out>/estimate.tum --run outputs/real/<run> [--out <out>/real_eval.json]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def yaw_of(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def evaluate(est: np.ndarray, cmd: np.ndarray, imu: np.ndarray, max_speed: float = 1.0) -> dict:
    t, p, q = est[:, 0], est[:, 1:4], est[:, 4:8]
    t0, t1 = t[0], t[-1]
    res = {"poses": int(len(t)), "duration_s": round(float(t1 - t0), 1)}
    # 0.5 s 一格重新取樣
    grid = np.arange(t0, t1, 0.5)
    if len(grid) < 3:
        return res
    px = np.interp(grid, t, p[:, 0]); py = np.interp(grid, t, p[:, 1])
    yaw = np.unwrap(yaw_of(q))
    yg = np.interp(grid, t, yaw)
    spd = np.hypot(np.diff(px), np.diff(py)) / 0.5
    bad = np.where(spd > max_speed)[0]
    res["diverged_at_s"] = round(float(grid[bad[0]] - t0), 1) if len(bad) else None
    res["max_speed_mps"] = round(float(spd.max()), 2)
    res["vio_path_m"] = round(float(np.hypot(np.diff(px), np.diff(py)).sum()), 2)
    # 指令距離
    sel = (cmd[:, 0] >= t0) & (cmd[:, 0] <= t1)
    c = cmd[sel]
    if len(c) > 1:
        dt = np.minimum(np.diff(c[:, 0]), 0.3)
        res["cmd_path_m"] = round(float(np.sum(np.abs(c[:-1, 1]) * dt)), 2)
        res["path_ratio"] = round(res["vio_path_m"] / res["cmd_path_m"], 2) if res["cmd_path_m"] > 0.05 else None
    # 陀螺儀航向
    si = (imu[:, 0] >= t0) & (imu[:, 0] <= t1)
    it, gz = imu[si, 0], imu[si, 1]
    if len(it) > 10:
        gyaw = np.concatenate([[0.0], np.cumsum(0.5 * (gz[1:] + gz[:-1]) * np.diff(it))])
        gg = np.interp(grid, it, gyaw)
        k = 2   # 1 s
        d_vio, d_gyro = yg[k:] - yg[:-k], gg[k:] - gg[:-k]
        err = np.degrees(d_vio - d_gyro)
        res["yaw_err_rms_deg_per_s"] = round(float(np.sqrt(np.mean(err ** 2))), 2)
        res["gyro_turn_total_deg"] = round(float(np.degrees(np.abs(np.diff(gg)).sum())), 0)
    # 停著（動過之後、指令歸零 > 1 s）
    if len(c) > 1:
        moving = (np.abs(c[:, 1]) > 0.01) | (np.abs(c[:, 2]) > 0.01)
        first = c[moving, 0].min() if moving.any() else None
        still_spd = []
        if first is not None:
            for g0, s_ in zip(grid[:-1], spd):
                if g0 < first:
                    continue
                j = np.searchsorted(c[:, 0], g0) - 1
                recent = c[(c[:, 0] > g0 - 1.0) & (c[:, 0] <= g0 + 0.5)]
                zero_now = j < 0 or g0 - c[j, 0] > 0.3 or (abs(c[j, 1]) < 0.01 and abs(c[j, 2]) < 0.01)
                if zero_now and not ((np.abs(recent[:, 1]) > 0.01) | (np.abs(recent[:, 2]) > 0.01)).any():
                    still_spd.append(s_)
        if still_spd:
            res["still_samples"] = len(still_spd)
            res["still_speed_median_mps"] = round(float(np.median(still_spd)), 3)
            res["still_speed_max_mps"] = round(float(np.max(still_spd)), 3)
    res["end_to_start_m"] = round(float(math.hypot(px[-1] - px[0], py[-1] - py[0])), 2)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--est", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    est = np.loadtxt(a.est, ndmin=2)
    if est.size == 0:
        print(json.dumps({"poses": 0}))
        return 1
    res = evaluate(est, np.load(a.run / "cmd_vel.npy"), np.load(a.run / "imu_gz_acc.npy"))
    if a.out:
        a.out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
