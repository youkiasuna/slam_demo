#!/usr/bin/env bash
# 清掉上一次模擬（尤其是手動中止的）留下的東西。一次只跑一個模擬時，在 run_nav_sim.sh 之前執行：
#   pixi run bash scripts/clean_sim_leftovers.sh [ROS_DOMAIN_ID]
#
# 1. 殘留的節點：b8 手動中止後一個 vio_guard 活了 79 分鐘，之後每次模擬都多一個節點在發 /cmd_vel 與 /vio_guard/state。
#    ee303 是多人共用帳號，只殺本專案的：nav/*.py 節點，以及命令列帶本專案 outputs/nav/ 執行目錄的程序
#    （Nav2、Gazebo、OpenVINS 的參數都指向執行目錄）。
# 2. FastDDS 共享記憶體：被 SIGKILL 的程序（VIO 恢復時會強制結束 OpenVINS）留下持有中的鎖，影像這類大訊息走共享記憶體，
#    之後同一個 domain 的模擬收不到影像（b8 連續 8 次「逾時，沒有收到 /camera/image_raw」，其他小訊息正常）。
#    `fastdds shm clean` 不會清這種檔案；這裡刪掉該 domain 埠範圍內、自己的、沒有程序開著的。
# 詳見更新紀錄 022。
set -u
DOMAIN="${1:-${NAV_DOMAIN_ID:-66}}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

for pat in "python nav/[v]io_guard.py" "python nav/[r]elocalizer.py" "python nav/[l]ive_mapper.py" \
           "python nav/[s]lam_tf_bridge.py" "python nav/[e]xcitation.py" "python nav/[r]un_goals.py" \
           "$ROOT/outputs/[n]av/"; do
  pkill -u "$USER" -f "$pat" 2>/dev/null
done
sleep 2

fastdds shm clean > /dev/null 2>&1
base=$((7400 + 250 * DOMAIN))   # RTPS 埠：7400 + 250 × domain 起 250 個
removed=0
for f in /dev/shm/fastrtps_port* /dev/shm/sem.fastrtps_port*; do
  [[ -e $f && -O $f ]] || continue
  port=$(basename "$f" | grep -oE "port[0-9]+" | grep -oE "[0-9]+")
  [[ -n $port && $port -ge $base && $port -lt $((base + 250)) ]] || continue
  if ! lsof "$f" > /dev/null 2>&1; then
    rm -f "$f" && removed=$((removed + 1))
  fi
done
echo "domain $DOMAIN：清掉 $removed 個共享記憶體檔"
