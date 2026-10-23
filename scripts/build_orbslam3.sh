#!/usr/bin/env bash
# 下載固定版本的 ORB-SLAM3、套用補丁並編譯（只編函式庫與 mono_inertial_euroc）。
# 在 orbslam 環境內執行：pixi run -e orbslam build-orbslam3
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT/third_party/ORB_SLAM3"
COMMIT=4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4

if [[ ! -d "$SRC/.git" ]]; then
  git clone https://github.com/UZ-SLAMLab/ORB_SLAM3.git "$SRC"
fi
cd "$SRC"
if git diff --quiet; then
  git checkout -q "$COMMIT"
  git apply "$ROOT/patches/orb_slam3.patch"
fi

CM=(-DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_PREFIX_PATH="$CONDA_PREFIX")
for d in DBoW2 g2o; do
  cmake -S "Thirdparty/$d" -B "Thirdparty/$d/build" "${CM[@]}"
  make -C "Thirdparty/$d/build" -j"$(nproc)"
done
# Sophus 只用到標頭檔，設定即可（它自帶的測試在新編譯器上會失敗）
cmake -S Thirdparty/Sophus -B Thirdparty/Sophus/build "${CM[@]}" -DBUILD_TESTS=OFF
[[ -f Vocabulary/ORBvoc.txt ]] || tar -xf Vocabulary/ORBvoc.txt.tar.gz -C Vocabulary
cmake -S . -B build "${CM[@]}"
make -C build -j"$(nproc)" ORB_SLAM3 mono_inertial_euroc
echo "完成：$SRC/Examples/Monocular-Inertial/mono_inertial_euroc"
