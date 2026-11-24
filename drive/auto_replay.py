"""自動駕駛離線重播（更新紀錄 073）：錄影的畫面依序餵給 drive/autopilot.py，和人當時的遙控比較。

這是開環：車子當時是人開的，模型的指令沒有真的送出去，所以只能看「同樣的畫面，模型會怎麼做」，看不到模型自己開會不會越開越偏。
人的標籤和 drive/policy_data.py 一樣（畫面時間 + 0.2 s 的指令；停著、倒車、有指令但車沒動的不算），驗證區塊也一樣切（20 s 一塊、每 5 塊 1 塊），
所以「val」的畫面沒有拿去訓練。

每段輸出 <out>/<run>.csv（每張畫面一列），全部的統計寫 <out>/summary.json：
  - 模型單張 / 平滑後 和人的一致程度（平衡準確率、混淆矩陣），以及每分鐘換幾次類別（左右抖的程度）
  - 安全層：人往前開的畫面裡被擋下的比例（誤擋）；人從直走改成轉彎那一刻，前方中間的距離
  - 推論時間
--video <run 名稱>：另存那一段的疊圖影片（<out>/<run>.mp4）。

  pixi run -e depth python drive/auto_replay.py --runs outputs/real/space_s2b_* --out outputs/policy/replay_v2
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from drive.autopilot import PilotConfig, load_pilot  # noqa: E402
from drive.policy_data import label_at, motion_detector, split_of, steer_class  # noqa: E402


def human_label(t, cmd_t, cmd, moving, delay, turn_w, min_v=0.03):
    """和 policy_data.extract 相同的篩選：回傳 (v, w, 類別) 或 None。"""
    lab = label_at(t, cmd_t, cmd, delay)
    if lab is None or (abs(lab[0]) < min_v and abs(lab[1]) < turn_w) or lab[0] <= -min_v or not moving(t):
        return None
    return lab[0], lab[1], steer_class(lab[1], turn_w)


def confusion(pairs) -> dict:
    conf = np.zeros((3, 3), int)
    for t, p in pairs:
        conf[t, p] += 1
    recall = [conf[i, i] / conf[i].sum() if conf[i].sum() else float("nan") for i in range(3)]
    return {"n": int(conf.sum()), "accuracy": round(float(np.trace(conf) / max(conf.sum(), 1)), 3),
            "balanced_accuracy": round(float(np.nanmean(recall)), 3) if conf.sum() else None,
            "recall_left_straight_right": [round(float(r), 3) for r in recall], "confusion_true_rows": conf.tolist()}


def switches_per_min(rows, key) -> float | None:
    """連續畫面（間隔 < 0.5 s）之間換類別的次數 / 分鐘。"""
    n, dur = 0, 0.0
    for a, b in zip(rows, rows[1:]):
        dt = b["t"] - a["t"]
        if 0 < dt < 0.5:
            dur += dt
            n += a[key] != b[key]
    return round(60 * n / dur, 1) if dur > 0 else None


def draw(img, r) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    lines = [f"human {r['human_cls'] if r['human_cls'] >= 0 else '-'}  model raw {r['raw_cls']} smooth {r['cls']}  "
             f"cmd v {r['v']:.2f} w {r['w']:+.2f}{'  BLOCKED' if r['blocked'] else ''}",
             f"p L {r['p0']:.2f} S {r['p1']:.2f} R {r['p2']:.2f}   clear L {r['cl_left']:.2f} C {r['cl_center']:.2f} R {r['cl_right']:.2f}"
             f"  floor a {r['floor_a']:.2f} b {r['floor_b']:.2f}  [{r['split']}]",
             "class 0 = left, 1 = straight, 2 = right; arrows: green human, red model"]
    for i, s in enumerate(lines):
        cv2.putText(out, s, (8, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, s, (8, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    # 指令箭頭：人（綠）與模型（紅）
    cx, cy = w // 2, h - 30
    for (v, ww), color in (((r["human_v"], r["human_w"]), (0, 200, 0)), ((r["v"], r["w"]), (0, 0, 255))):
        if np.isnan(v):
            continue
        cv2.arrowedLine(out, (cx, cy), (int(cx - 120 * ww), int(cy - 300 * v)), color, 3, tipLength=0.25)
    return out


def replay(run: Path, pilot, out: Path, a, video: bool) -> list[dict]:
    from bag_utils import read_timed
    bag = run / "bag"
    cmd_t, cmd = [], []
    for _, t_ns, m in read_timed(bag, ["/cmd_vel"]):
        cmd_t.append(t_ns * 1e-9)
        cmd.append((m.linear.x, m.angular.z))
    moving = motion_detector(bag, 0.1)
    pilot.reset()
    rows, t0, writer = [], None, None
    for _, _, m in read_timed(bag, ["/camera/image_raw"]):
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        t0 = t if t0 is None else t0
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)
        if m.encoding.lower().startswith("rgb"):
            img = img[..., ::-1]
        d = pilot.step(t, img)
        lab = human_label(t, cmd_t, cmd, moving, a.label_delay_s, a.turn_w) if cmd_t else None
        cl = d.clearance
        r = {"t": t, "split": split_of(t, t0, a.block_s, a.val_every),
             "human_v": lab[0] if lab else float("nan"), "human_w": lab[1] if lab else float("nan"),
             "human_cls": lab[2] if lab else -1, "raw_cls": d.raw_cls, "cls": d.cls, "v": d.v, "w": d.w,
             "p0": d.p[0], "p1": d.p[1], "p2": d.p[2], "blocked": int(d.blocked),
             "cl_left": cl.left if cl else float("nan"), "cl_center": cl.center if cl else float("nan"),
             "cl_right": cl.right if cl else float("nan"),
             "floor_a": d.floor[0] if d.floor else float("nan"), "floor_b": d.floor[1] if d.floor else float("nan"),
             "ms_policy": d.ms.get("policy", 0.0), "ms_depth": d.ms.get("depth", 0.0)}
        rows.append(r)
        if video:
            if writer is None:
                writer = cv2.VideoWriter(str(out / f"{run.name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 15, (m.width, m.height))
            writer.write(draw(img, r))
    if writer is not None:
        writer.release()
    with open(out / f"{run.name}.csv", "w", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
    return rows


def summarize(rows: list[dict], stop_m: float) -> dict:
    s = {"frames": len(rows), "labelled": sum(r["human_cls"] >= 0 for r in rows)}
    for split in ("val", "train"):
        sel = [r for r in rows if r["split"] == split and r["human_cls"] >= 0]
        s[split] = {"model_raw": confusion([(r["human_cls"], r["raw_cls"]) for r in sel]),
                    "smoothed": confusion([(r["human_cls"], r["cls"]) for r in sel])}
    s["switches_per_min"] = {"raw": switches_per_min(rows, "raw_cls"), "smoothed": switches_per_min(rows, "cls"),
                             "human": switches_per_min([r for r in rows if r["human_cls"] >= 0], "human_cls")}
    if rows and not np.isnan(rows[0]["cl_center"]):
        fwd = [r for r in rows if r["human_cls"] == 1 and r["human_v"] > 0.05]
        s["safety"] = {"stop_m": stop_m,
                       "human_forward_frames": len(fwd),
                       "human_forward_center_below_stop": round(float(np.mean([r["cl_center"] < stop_m for r in fwd])), 4) if fwd else None,
                       "blocked_frames_all": int(sum(r["blocked"] for r in rows)),
                       "center_pct_1_5_10_25_50": [round(float(x), 2) for x in np.percentile([r["cl_center"] for r in rows], [1, 5, 10, 25, 50])],
                       "center_below_2m_frac": round(float(np.mean([r["cl_center"] < 2.0 for r in rows])), 3),
                       "floor_a_pct_10_50_90": [round(float(x), 3) for x in np.percentile([r["floor_a"] for r in rows], [10, 50, 90])],
                       "floor_b_pct_10_50_90": [round(float(x), 3) for x in np.percentile([r["floor_b"] for r in rows], [10, 50, 90])]}
        # 人從直走改成轉彎（前一張直走、這張轉彎）那一刻的前方中間距離
        onsets = [b["cl_center"] for a_, b in zip(rows, rows[1:]) if a_["human_cls"] == 1 and b["human_cls"] in (0, 2)
                  and 0 < b["t"] - a_["t"] < 0.5]
        s["safety"]["center_at_human_turn_onsets"] = [round(float(x), 2) for x in onsets]
    ms_p = [r["ms_policy"] for r in rows]
    ms_d = [r["ms_depth"] for r in rows]
    s["ms_median"] = {"policy": round(float(np.median(ms_p)), 1) if rows else None,
                      "depth": round(float(np.median(ms_d)), 1) if rows else None}
    return s


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--policy", type=Path, default=ROOT / "outputs" / "policy" / "bc_v2" / "best.pt")
    ap.add_argument("--depth", type=Path, default=ROOT / "outputs" / "distill" / "student_real" / "best.pt",
                    help="學生深度模型；給空字串不用安全層")
    ap.add_argument("--car", type=Path, default=ROOT / "hw" / "car.yaml")
    ap.add_argument("--video", nargs="*", default=[], help="要存疊圖影片的 run 名稱（開頭符合即可）")
    ap.add_argument("--label-delay-s", type=float, default=0.2)
    ap.add_argument("--turn-w", type=float, default=0.15)
    ap.add_argument("--block-s", type=float, default=20.0)
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--ema-s", type=float, default=PilotConfig.ema_s)
    ap.add_argument("--margin", type=float, default=PilotConfig.margin)
    ap.add_argument("--stop-m", type=float, default=PilotConfig.stop_m)
    ap.add_argument("--torch-threads", type=int, default=2)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.torch_threads)
    cv2.setNumThreads(1)
    cfg = PilotConfig(ema_s=a.ema_s, margin=a.margin, stop_m=a.stop_m)
    depth = a.depth if str(a.depth) not in ("", ".") else None
    pilot = load_pilot(a.policy, depth, a.car, cfg)
    a.out.mkdir(parents=True, exist_ok=True)
    summary, all_rows = {"policy": str(a.policy), "depth": str(depth), "config": cfg.__dict__, "runs": {}}, []
    for run in a.runs:
        rows = replay(run, pilot, a.out, a, any(run.name.startswith(v) for v in a.video))
        s = summarize(rows, a.stop_m)
        summary["runs"][run.name] = s
        all_rows += rows
        v = s["val"]
        print(f"{run.name}：{s['frames']} 張、有人標籤 {s['labelled']}；val 平衡準確率 單張 {v['model_raw']['balanced_accuracy']} "
              f"平滑 {v['smoothed']['balanced_accuracy']}；換類別/分 單張 {s['switches_per_min']['raw']} 平滑 {s['switches_per_min']['smoothed']} "
              f"人 {s['switches_per_min']['human']}；推論 {s['ms_median']}", flush=True)
    summary["all"] = summarize(all_rows, a.stop_m)
    summary["all"]["switches_per_min"] = {k: None for k in ("raw", "smoothed", "human")}   # 跨段不連續，看各段的
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    al = summary["all"]
    print(f"全部 val：單張 {al['val']['model_raw']['balanced_accuracy']}、平滑 {al['val']['smoothed']['balanced_accuracy']}；"
          f"安全層 {al.get('safety', {}).get('human_forward_center_below_stop')}（人往前開時被判太近的比例）；寫入 {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
