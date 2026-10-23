#!/usr/bin/env bash
# 編譯 ESP32 韌體（檢查用；燒錄可用 Arduino IDE 或在最後加 upload）。
# 工具鏈裝在 third_party/arduino（不進 git）：arduino-cli 1.1.1 + esp32 核心 3.0.7。
# 沒有 secrets.h 時用 secrets.example.h 代替，只為了能編譯。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOLS="$ROOT/third_party/arduino"
export ARDUINO_DIRECTORIES_DATA="$TOOLS/data" ARDUINO_DIRECTORIES_DOWNLOADS="$TOOLS/staging" ARDUINO_DIRECTORIES_USER="$TOOLS/user"
mkdir -p "$TOOLS"
if [[ ! -x "$TOOLS/arduino-cli" ]]; then
  curl -fsSL https://github.com/arduino/arduino-cli/releases/download/v1.1.1/arduino-cli_1.1.1_Linux_64bit.tar.gz \
    | tar xz -C "$TOOLS" arduino-cli
fi
CLI="$TOOLS/arduino-cli"
if ! "$CLI" core list 2>/dev/null | grep -q "esp32:esp32 *3.0.7"; then
  "$CLI" config init --overwrite --additional-urls https://espressif.github.io/arduino-esp32/package_esp32_index.json
  "$CLI" core update-index
  "$CLI" core install esp32:esp32@3.0.7
fi

BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT
cp -r "$ROOT/firmware/esp32_car" "$BUILD/"
[[ -f "$BUILD/esp32_car/secrets.h" ]] || cp "$BUILD/esp32_car/secrets.example.h" "$BUILD/esp32_car/secrets.h"
"$CLI" compile --warnings all -b esp32:esp32:esp32 "$BUILD/esp32_car" "$@"
