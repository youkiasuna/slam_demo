"""SLAM 軌跡評估：和 Gazebo 真值比較，輸出 JSON 與俯視圖。

指標：
  ate_se3_m        整條軌跡 SE(3) 對齊（不調尺度）後的位置 RMSE；VIO 應已有公尺尺度
  scale            Sim(3) 對齊得到的尺度；1.0 表示尺度正確
  segment_scale    每 10 s 的路程比（估計 / 真值）：誤差中位數、p90、低於 0.6（塌縮）與高於 1/0.6（暴衝）的段數
  rpe_1m_m         每走 1 m 的相對位置誤差（RMSE）
  rot_ate_deg      SE(3) 對齊後的旋轉誤差（RMSE）
  ate_posyaw_m     只對齊位置與航向（4 自由度）後的位置 RMSE；VIO 已對齊重力，這是 VIO 的標準評估方式
  end_error_*      只用開頭一段做 4 自由度對齊後的終點誤差，最接近實際使用時的累積漂移
  init_delay_s     真值開始到 SLAM 第一筆輸出的時間
  availability     車子開始移動後，有可用位姿的時間比例（扣除中斷）；導航能用多少時間看這個
  gaps             SLAM 輸出中斷超過門檻的次數與總時間
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import matplotlib
import numpy as np
from evo.core import metrics, sync
from evo.core.trajectory import PoseTrajectory3D
from evo.tools import file_interface

from frames import t_base_sensor

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def to_base_frame(traj: PoseTrajectory3D, t_base_sensor: np.ndarray) -> PoseTrajectory3D:
    """感測器位姿 T_w_sensor → base_link 位姿 T_w_base = T_w_sensor · T_sensor_base。"""
    t_sensor_base = np.linalg.inv(t_base_sensor)
    poses = [p @ t_sensor_base for p in traj.poses_se3]
    return PoseTrajectory3D(poses_se3=poses, timestamps=traj.timestamps.copy())


def align_posyaw(est_xyz: np.ndarray, ref_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """只估航向角與平移，讓 est 對齊 ref。點共線時仍有唯一解（只要不是全部同一點）。"""
    est_c, ref_c = est_xyz.mean(axis=0), ref_xyz.mean(axis=0)
    a, b = est_xyz[:, :2] - est_c[:2], ref_xyz[:, :2] - ref_c[:2]
    yaw = np.arctan2(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]), np.sum(a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1]))
    r = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    return r, ref_c - r @ est_c


def path_length(xyz: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum()) if len(xyz) > 1 else 0.0


def segment_scale(t: np.ndarray, ref_xyz: np.ndarray, est_xyz: np.ndarray, window_s: float = 10.0,
                  min_path_m: float = 0.3, collapse_ratio: float = 0.6) -> dict:
    """每 window_s 秒一段的路程比（估計 / 真值）。整條軌跡的 Sim(3) 尺度看不到短時間的尺度塌縮
    （例如等速慢行 20 s 估成一半速度，更新紀錄 021），這裡逐段看；ratio < collapse_ratio 算塌縮（和 vio_guard 的 0.6 一致），
    ratio > 1 / collapse_ratio 算暴衝（單目在弱激勵下發散時是這種，更新紀錄 056）。"""
    ratios = []
    start = t[0]
    while start + window_s <= t[-1]:
        sel = (t >= start) & (t < start + window_s)
        truth_len = path_length(ref_xyz[sel])
        if sel.sum() >= 2 and truth_len >= min_path_m:
            ratios.append(path_length(est_xyz[sel]) / truth_len)
        start += window_s
    if not ratios:
        return {"window_s": window_s, "windows": 0}
    r = np.array(ratios)
    err = np.abs(r - 1)
    return {"window_s": window_s, "windows": int(len(r)), "median_abs_err": float(np.median(err)),
            "p90_abs_err": float(np.percentile(err, 90)), "min_ratio": float(r.min()), "max_ratio": float(r.max()),
            "collapse_windows": int((r < collapse_ratio).sum()), "blowup_windows": int((r > 1 / collapse_ratio).sum())}


def evaluate(truth: PoseTrajectory3D, est: PoseTrajectory3D, head_align_s: float, gap_s: float) -> tuple[dict, dict]:
    report: dict = {}
    est_times = est.timestamps
    report["init_delay_s"] = float(est_times[0] - truth.timestamps[0])
    dt = np.diff(est_times)
    gaps = dt[dt > gap_s]
    report["gaps"] = {"threshold_s": gap_s, "count": int(len(gaps)), "total_s": float(gaps.sum())}
    report["est_rate_hz"] = float((len(est_times) - 1) / (est_times[-1] - est_times[0])) if len(est_times) > 1 else 0.0
    covered_end = min(est_times[-1], truth.timestamps[-1])
    report["coverage"] = float((covered_end - est_times[0]) / (truth.timestamps[-1] - est_times[0]))
    moved = np.linalg.norm(truth.positions_xyz - truth.positions_xyz[0], axis=1) > 0.05
    motion_start = float(truth.timestamps[np.argmax(moved)]) if moved.any() else float(truth.timestamps[0])
    usable = max(0.0, covered_end - max(est_times[0], motion_start)) - float(gaps.sum())
    report["motion_start_s"] = motion_start
    report["availability"] = float(max(0.0, usable) / (truth.timestamps[-1] - motion_start))

    ref, est_sync = sync.associate_trajectories(truth, est, max_diff=0.02)
    report["matched_poses"] = int(ref.num_poses)
    report["truth_path_m"] = path_length(ref.positions_xyz)
    report["segment_scale"] = segment_scale(ref.timestamps, ref.positions_xyz, est_sync.positions_xyz)

    est_se3 = copy.deepcopy(est_sync)
    est_se3.align(ref, correct_scale=False)
    ape = metrics.APE(metrics.PoseRelation.translation_part)
    ape.process_data((ref, est_se3))
    report["ate_se3_m"] = float(ape.get_statistic(metrics.StatisticsType.rmse))
    report["ate_se3_max_m"] = float(ape.get_statistic(metrics.StatisticsType.max))
    rot = metrics.APE(metrics.PoseRelation.rotation_angle_deg)
    rot.process_data((ref, est_se3))
    report["rot_ate_deg"] = float(rot.get_statistic(metrics.StatisticsType.rmse))

    est_sim3 = copy.deepcopy(est_sync)
    _, _, scale = est_sim3.align(ref, correct_scale=True)
    report["scale"] = float(scale)
    ape_sim3 = metrics.APE(metrics.PoseRelation.translation_part)
    ape_sim3.process_data((ref, est_sim3))
    report["ate_sim3_m"] = float(ape_sim3.get_statistic(metrics.StatisticsType.rmse))

    try:
        rpe = metrics.RPE(metrics.PoseRelation.translation_part, delta=1.0, delta_unit=metrics.Unit.meters,
                          all_pairs=False)
        rpe.process_data((ref, est_sync))
        report["rpe_1m_m"] = float(rpe.get_statistic(metrics.StatisticsType.rmse))
    except Exception as exc:  # 軌跡太短時 evo 會丟例外
        report["rpe_1m_m"] = None
        report["rpe_error"] = str(exc)

    r, t = align_posyaw(est_sync.positions_xyz, ref.positions_xyz)
    posyaw = (r @ est_sync.positions_xyz.T).T + t
    report["ate_posyaw_m"] = float(np.sqrt(np.mean(np.sum((posyaw - ref.positions_xyz) ** 2, axis=1))))

    # 開頭對齊：從 SLAM 開始輸出起算 head_align_s 秒，且要有實際移動
    head = ref.timestamps <= ref.timestamps[0] + head_align_s
    if head.sum() >= 10 and path_length(ref.positions_xyz[head]) > 0.3:
        r, t = align_posyaw(est_sync.positions_xyz[head], ref.positions_xyz[head])
        head_aligned = (r @ est_sync.positions_xyz.T).T + t
        end_err = float(np.linalg.norm(head_aligned[-1] - ref.positions_xyz[-1]))
        report["end_error_m"] = end_err
        report["end_error_pct_of_path"] = 100 * end_err / report["truth_path_m"] if report["truth_path_m"] else None
    else:
        head_aligned = None
        report["end_error_m"] = None
        report["end_error_note"] = f"開頭 {head_align_s} s 內移動不足，無法做開頭對齊"
    return report, {"ref": ref, "est_se3": est_se3, "head_aligned": head_aligned}


def plot(path: Path, data: dict, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ref = data["ref"].positions_xyz
    ax.plot(ref[:, 0], ref[:, 1], color="black", lw=2, label="Gazebo truth")
    est = data["est_se3"].positions_xyz
    ax.plot(est[:, 0], est[:, 1], color="#d1495b", lw=1.2, label="SLAM (SE3 aligned)")
    if data["head_aligned"] is not None:
        h = data["head_aligned"]
        ax.plot(h[:, 0], h[:, 1], color="#2e86ab", lw=1, ls="--", label="SLAM (head aligned)")
    ax.scatter(ref[0, 0], ref[0, 1], color="green", zorder=3, label="start")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--truth", type=Path, required=True, help="真值 TUM（export_truth.py）")
    parser.add_argument("--est", type=Path, required=True, help="SLAM 輸出 TUM")
    parser.add_argument("--manifest", type=Path, required=True, help="場景清單（感測器安裝位置）")
    parser.add_argument("--sensor", choices=("base", "imu", "camera"), required=True,
                        help="SLAM 輸出的是哪個座標系的位姿")
    parser.add_argument("--head-align-s", type=float, default=15.0)
    parser.add_argument("--gap-s", type=float, default=0.5)
    parser.add_argument("--label", default="slam")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    truth = file_interface.read_tum_trajectory_file(str(args.truth))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    est = to_base_frame(file_interface.read_tum_trajectory_file(str(args.est)), t_base_sensor(manifest, args.sensor))
    report, data = evaluate(truth, est, args.head_align_s, args.gap_s)
    report = {"label": args.label, "truth": str(args.truth), "est": str(args.est), **report}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"eval_{args.label}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                                          encoding="utf-8")
    plot(args.out_dir / f"traj_{args.label}.png", data,
         f"{args.label}: ATE {report['ate_se3_m']:.3f} m, scale {report['scale']:.3f}")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
