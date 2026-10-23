"""從錄影匯出 Gazebo 真值軌跡（TUM 格式：t x y z qx qy qz qw，base_link 位姿）。"""

from __future__ import annotations

import argparse
from pathlib import Path

from bag_utils import pose_to_tum, read_messages, stamp_s


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--topic", default="/sim/truth_odom")
    args = parser.parse_args()
    lines = [pose_to_tum(stamp_s(msg), msg.pose.pose) for _, msg in read_messages(args.bag, [args.topic])]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(lines)} 筆 → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
