from pathlib import Path

import numpy as np
import pytest

from hw.launcher import find_maps, map_image, start_env


def make_map(root: Path, rel: str) -> Path:
    d = root / rel
    d.mkdir(parents=True)
    lo = np.zeros((40, 40))
    lo[10:20, 10:20] = -3.0
    lo[20, 10:20] = 3.0
    np.savez(d / "map.npz", logodds=lo)
    (d / "keyframes.pkl").write_bytes(b"x")
    return d


def test_find_maps_and_image(tmp_path):
    a = make_map(tmp_path, "outputs/maps/room")
    make_map(tmp_path, "outputs/day_1216/mappkg_ip14")
    (tmp_path / "outputs/maps/half").mkdir()          # 沒有檔案的目錄不算
    maps = find_maps(tmp_path)
    assert set(maps) == {"room", "mappkg_ip14"} and maps["room"] == a
    img = map_image(a / "map.npz")
    assert img.shape == (21, 20) and {0, 255} <= set(np.unique(img))


def test_start_env_validates_input(tmp_path):
    a = make_map(tmp_path, "outputs/maps/room")
    maps = find_maps(tmp_path)
    env = start_env("load", "room", "192.168.1.5", maps, tmp_path)
    assert env["MAP_LOAD"] == str(a) and env["APP_FLOW"] == "1" and "MAP_SAVE" not in env
    assert env["MAP_SCAN_SAVE"].startswith(str(tmp_path / "outputs/maps/room_scan_"))   # 補掃結果另存，不覆蓋
    again = Path(env["MAP_SCAN_SAVE"]).name                                             # 再載入補掃過的圖，名稱不會越接越長
    env2 = start_env("load", again, "192.168.1.5", {again: a}, tmp_path)
    assert Path(env2["MAP_SCAN_SAVE"]).name.count("_scan_") == 1
    assert start_env("new", "lab2", "192.168.1.5", maps, tmp_path)["MAP_SAVE"].endswith("outputs/maps/lab2")
    assert start_env("new", "lab3", "192.168.1.5", maps, tmp_path)["AUTO"] == "1"
    auto = start_env("auto", "", "192.168.1.5", maps, tmp_path)
    assert auto["RECORD_ONLY"] == auto["AUTO"] == "1" and "MAP_SAVE" not in auto and "MAP_LOAD" not in auto
    for mode, name, ip in (("new", "../x", "192.168.1.5"), ("new", "room", "192.168.1.5"), ("load", "nope", "192.168.1.5"),
                           ("new", "lab2", "a.b; rm"), ("other", "lab2", "192.168.1.5")):
        with pytest.raises(ValueError):
            start_env(mode, name, ip, maps, tmp_path)
