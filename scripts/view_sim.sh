#!/usr/bin/env bash
# 在主機桌面開 Gazebo 畫面與 RViz，連到正在跑的閉環模擬（run_nav_sim.sh / nav_benchmark.sh）。
# 只看不控制：模擬本身照常跑；關掉視窗不影響模擬。RViz 的「2D Goal Pose」可以手動點目標。
# 用法（pixi 環境內，另一個終端先跑模擬）：bash scripts/view_sim.sh
# 環境變數：NAV_DOMAIN_ID（預設 66，與 run_nav_sim.sh 相同）、NO_GAZEBO=1（只開 RViz）、
#   INTERACTIVE=1（互動模式，更新紀錄 053：Gazebo 載入「目標箭頭」外掛，在地面上拉箭頭指定目標；RViz 的 2D Goal Pose 改發
#   /sim/goal_arrow，交給 nav/goal_marker.py）、USE_SIM_TIME（預設 true；實車 scripts/run_real.sh 給 false 並 NO_GAZEBO=1）
# 遠端執行時預設開在主機的 :0 桌面。
set -euo pipefail
export ROS_DOMAIN_ID="${NAV_DOMAIN_ID:-66}"
export GZ_PARTITION="${GZ_PARTITION:-slam_demo_$ROS_DOMAIN_ID}"
export DISPLAY="${DISPLAY:-:0}"
if [[ -z "${XAUTHORITY:-}" && -f "/run/user/$(id -u)/gdm/Xauthority" ]]; then
  export XAUTHORITY="/run/user/$(id -u)/gdm/Xauthority"
fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

RVIZ_CFG="$ROOT/nav/config/slam_demo.rviz"
GZ_ARGS=()
PLUGIN_DIR="$ROOT/build/gui_plugins"
mkdir -p "$PLUGIN_DIR"
if [[ "${INTERACTIVE:-0}" == 1 && "${NO_GAZEBO:-0}" != 1 ]]; then
  [[ -f "$PLUGIN_DIR/libGoalArrow.so" ]] || bash "$ROOT/scripts/build_gui_plugins.sh"
  export GZ_GUI_PLUGIN_PATH="$PLUGIN_DIR${GZ_GUI_PLUGIN_PATH:+:$GZ_GUI_PLUGIN_PATH}"
  # 目標箭頭外掛也會藏起 Gazebo 的重置鈕（<hide_reset>）
  cat "${CONDA_PREFIX:?要在 pixi 環境內執行}/share/gz/gz-sim8/gui/gui.config" \
      "$ROOT/sim/gui_plugins/goal_arrow/plugin.config" > "$PLUGIN_DIR/gui_interactive.config"
  GZ_ARGS=(--gui-config "$PLUGIN_DIR/gui_interactive.config")
fi
if [[ "${INTERACTIVE:-0}" == 1 ]]; then
  sed 's|^\(\s*Value: \)/goal_pose$|\1/sim/goal_arrow|' "$RVIZ_CFG" > "$PLUGIN_DIR/slam_demo_interactive.rviz"
  grep -q "Value: /sim/goal_arrow" "$PLUGIN_DIR/slam_demo_interactive.rviz" || { echo "RViz 設定找不到 /goal_pose" >&2; exit 1; }
  RVIZ_CFG="$PLUGIN_DIR/slam_demo_interactive.rviz"
fi

PIDS=()
trap 'kill "${PIDS[@]}" 2>/dev/null || true' EXIT
if [[ "${NO_GAZEBO:-0}" != 1 ]]; then
  gz sim -g -v 1 "${GZ_ARGS[@]}" > /dev/null 2>&1 &
  PIDS+=("$!")
fi
rviz2 -d "$RVIZ_CFG" --ros-args -p use_sim_time:="${USE_SIM_TIME:-true}" > /dev/null 2>&1 &
PIDS+=("$!")
echo "已開啟（DISPLAY=$DISPLAY、ROS_DOMAIN_ID=$ROS_DOMAIN_ID、GZ_PARTITION=$GZ_PARTITION），Ctrl+C 關閉"
wait
