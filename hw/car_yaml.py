"""校正工具把結果寫回 hw/car.yaml（更新紀錄 062）：只改指定 key 的值，保留註解與排版。

car.yaml 只有兩層（頂層 key 與一層子區塊，例如 imu.gyro_noise_density），所以逐行找就夠，不需要保留註解的 YAML 函式庫。
寫入前先備份成 car.yaml.bak，寫完重新解析確認值對了。

  from hw.car_yaml import update_car_yaml
  update_car_yaml(Path("hw/car.yaml"), {"imu.gyro_noise_density": 2.1e-4, "track_width": 0.26})
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import yaml

LINE = re.compile(r"^(?P<indent>\s*)(?P<key>[A-Za-z_][A-Za-z0-9_]*):(?P<sp>\s*)(?P<value>[^#\n]*?)(?P<tail>\s*(#.*)?)$")


def format_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return f"{v:.4g}" if abs(v) >= 1e-3 or v == 0 else f"{v:.2e}"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(format_value(x) for x in v) + "]"
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)     # YAML 的雙引號字串和 JSON 相容（裡面的 " 會跳脫）
    return str(v)


def update_text(text: str, updates: dict[str, object]) -> str:
    """updates 的 key 是 "頂層" 或 "區塊.子項"；找不到就報錯（避免打錯字悄悄沒寫進去）。"""
    lines = text.splitlines()
    section, found = None, set()
    for i, line in enumerate(lines):
        m = LINE.match(line)
        if not m:
            continue
        key = m["key"] if not m["indent"] else f"{section}.{m['key']}"
        if not m["indent"]:
            section = m["key"]
        if key in updates and m["value"].strip():
            new = format_value(updates[key])
            tail = m["tail"]
            if tail.strip():   # 註解原本對齊在某一欄，值變長變短時盡量維持
                pad = max(1, len(m["value"]) + len(tail) - len(tail.lstrip()) - len(new))
                tail = " " * pad + tail.lstrip()
            lines[i] = f"{m['indent']}{m['key']}:{m['sp'] or ' '}{new}{tail}"
            found.add(key)
    missing = set(updates) - found
    if missing:
        raise KeyError(f"car.yaml 沒有這些參數：{sorted(missing)}")
    return "\n".join(lines) + "\n"


def get(car: dict, key: str):
    node = car
    for part in key.split("."):
        node = node[part]
    return node


def update_car_yaml(path: Path, updates: dict[str, object]) -> None:
    text = path.read_text(encoding="utf-8")
    new = update_text(text, updates)
    car = yaml.safe_load(new)
    for key, value in updates.items():
        got = get(car, key)
        ok = (abs(got - value) <= 1e-3 * max(abs(value), 1e-9) + 1e-12) if isinstance(value, float) else got == value
        if not ok and not isinstance(value, (list, tuple)):
            raise ValueError(f"寫入後讀回 {key} = {got}，和要寫的 {value} 不同")
    shutil.copyfile(path, path.with_suffix(path.suffix + ".bak"))
    path.write_text(new, encoding="utf-8")
