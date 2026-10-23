#!/usr/bin/env bash
# 在主機桌面開 Gazebo 畫面與 RViz，連到正在跑的閉環模擬（run_nav_sim.sh / nav_benchmark.sh）。
# 只看不控制：模擬本身照常跑；關掉視窗不影響模擬。RViz 的「2D Goal Pose」可以手動點目標。
# 用法（pixi 環境內，另一個終端先跑模擬）：bash scripts/view_sim.sh
# 環境變數：NAV_DOMAIN_ID（預設 66，與 run_nav_sim.sh 相同）、NO_GAZEBO=1（只開 RViz）
# 遠端執行時預設開在主機的 :0 桌面。
set -euo pipefail
export ROS_DOMAIN_ID="${NAV_DOMAIN_ID:-66}"
export GZ_PARTITION="${GZ_PARTITION:-slam_demo_$ROS_DOMAIN_ID}"
export DISPLAY="${DISPLAY:-:0}"
if [[ -z "${XAUTHORITY:-}" && -f "/run/user/$(id -u)/gdm/Xauthority" ]]; then
  export XAUTHORITY="/run/user/$(id -u)/gdm/Xauthority"
fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

PIDS=()
trap 'kill "${PIDS[@]}" 2>/dev/null || true' EXIT
if [[ "${NO_GAZEBO:-0}" != 1 ]]; then
  gz sim -g -v 1 > /dev/null 2>&1 &
  PIDS+=("$!")
fi
rviz2 -d "$ROOT/nav/config/slam_demo.rviz" --ros-args -p use_sim_time:=true > /dev/null 2>&1 &
PIDS+=("$!")
echo "已開啟（DISPLAY=$DISPLAY、ROS_DOMAIN_ID=$ROS_DOMAIN_ID、GZ_PARTITION=$GZ_PARTITION），Ctrl+C 關閉"
wait
