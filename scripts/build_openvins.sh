#!/usr/bin/env bash
# 下載固定版本的 OpenVINS、套用 Jazzy / OpenCV 5 / Eigen 5 / Boost 1.90 相容補丁並編譯。
# 在 pixi 環境內執行：pixi run build-openvins
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WS="$ROOT/third_party/ws"
SRC="$WS/src/open_vins"
COMMIT=69488123ed9362dd44b6f28e7f4680abbff1442b

mkdir -p "$WS/src"
if [[ ! -d "$SRC/.git" ]]; then
  git clone https://github.com/rpng/open_vins.git "$SRC"
fi
cd "$SRC"
if git diff --quiet; then
  git checkout -q "$COMMIT"
  git apply "$ROOT/patches/open_vins_jazzy.patch"
  # 靜止中初始化後也要發布位姿（VIO 失效恢復時車子是停著的）
  git apply "$ROOT/patches/open_vins_zupt_output.patch"
  # 外部「確定靜止」提示：vio_guard 知道馬達已停，強制 ZUPT（影像雜訊讓視差檢查在靜止時也常常不過，更新紀錄 018）
  git apply "$ROOT/patches/open_vins_stationary_hint.patch"
  # 重啟時沿用上一段的加速度計 bias（靜止初始化把水平 bias 當成傾角，原地旋轉時速度發散，更新紀錄 021）
  git apply "$ROOT/patches/open_vins_bias_prior.patch"
  # 外部「原地轉」提示：只約束 IMU 線速度為 0（恢復掃描時剛重啟的 VIO 會漂，更新紀錄 034）
  git apply "$ROOT/patches/open_vins_rotation_hint.patch"
  # 輪速編碼器的車身速度量測（use_wheel，預設關；只給比較實驗用，更新紀錄 058）
  git apply "$ROOT/patches/open_vins_wheel.patch"
fi

cd "$WS"
MAKEFLAGS="-j$(nproc)" colcon build --packages-up-to ov_msckf --cmake-args \
  -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_ARUCO_TAGS=OFF \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DCMAKE_PREFIX_PATH="$CONDA_PREFIX" \
  -DPython3_EXECUTABLE="$CONDA_PREFIX/bin/python" \
  -DEIGEN3_INCLUDE_DIR="$CONDA_PREFIX/include/eigen3" \
  "-DCMAKE_CXX_FLAGS=-include cassert"
echo "完成：source $WS/install/setup.bash"
