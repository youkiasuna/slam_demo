#!/usr/bin/env python3
"""啟動頁（更新紀錄 134）：瀏覽器選「建新地圖」或用舊地圖，啟動 / 停止 scripts/run_real.sh 和遙控網頁，不用打指令。

  pixi run python hw/launcher.py                 # http://<主機 IP>:8440
  pixi run python hw/launcher.py --replay outputs/real/<run>/bag   # 不接硬體，重播錄影測流程

同一時間只跑一輪。沒有登入機制：同一個網路上開得到這個網址的人都能啟動（和遙控網頁一樣）。
"""
from __future__ import annotations

import argparse
import datetime
import ipaddress
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MAPS = ROOT / "outputs" / "maps"
PHASES = {None: "啟動中：等手機連上", "starting": "啟動中：等手機連上", "mapping": "建圖：到遙控網頁開車", "loop_closing": "迴環修正中", "nav_starting": "啟動導航中",
          "review": "確認地圖：到遙控網頁", "exploring": "自動補掃中", "boot_localizing": "認位置：到遙控網頁慢慢開、轉彎",
          "navigating": "可以導航：到遙控網頁點目標",
          "navigating_loaded": "可以導航：到遙控網頁點目標，或按自動補掃"}
NAME_RE = re.compile(r"[A-Za-z0-9_\-]{1,40}")


def find_maps(root: Path) -> dict[str, Path]:
    """地圖包（keyframes.pkl + map.npz）：outputs/maps/*，以及之前手動建的 outputs/day_*/mappkg*。新的排前面。"""
    found = [d for pat in ("outputs/maps/*", "outputs/day_*/mappkg*") for d in root.glob(pat)
             if (d / "map.npz").is_file() and (d / "keyframes.pkl").is_file()]
    found.sort(key=lambda d: (d / "map.npz").stat().st_mtime, reverse=True)
    maps: dict[str, Path] = {}
    for d in found:
        maps.setdefault(d.name, d)     # 同名時留新的
    return maps


def map_image(npz: Path) -> np.ndarray:
    """map.npz → 灰階圖（黑 = 障礙、白 = 空地、灰 = 沒看過），裁到看過的範圍。"""
    from mapping.occupancy import MapperParams
    lo = np.load(npz)["logodds"]
    p = MapperParams()
    img = np.full(lo.shape, 128, np.uint8)
    img[lo <= p.free_threshold] = 255
    img[lo >= p.occupied_threshold] = 0
    ys, xs = np.nonzero(img != 128)
    if len(ys):
        img = img[max(ys.min() - 5, 0):ys.max() + 6, max(xs.min() - 5, 0):xs.max() + 6]
    return img[::-1].copy()


def start_env(mode: str, name: str, esp32_ip: str, maps: dict[str, Path], root: Path, replay: str = "") -> dict[str, str]:
    """啟動 run_real.sh 的環境變數；輸入不合法就丟 ValueError。"""
    env = {"STOP_FRONT_M": "0.15", "FLOOR": "1", "TOPIC_TIMEOUT": "900", "APP_FLOW": "1", "REAL_DOMAIN_ID": "70"}
    if replay:
        env.update(REPLAY_BAG=replay, REPLAY_CMD_FROM="/cmd_vel_teleop", REAL_DOMAIN_ID="71")
    else:
        env["ESP32_IP"] = str(ipaddress.IPv4Address(esp32_ip))
    if mode == "auto":   # 141：看畫面自動駕駛（drive/auto_drive.py），不建地圖、沒有 VIO / Nav2，順便錄影
        env.update(RECORD_ONLY="1", AUTO="1", RUN_NAME="auto")
    elif mode == "new":
        if not NAME_RE.fullmatch(name):
            raise ValueError("地圖名稱只能用英文、數字、底線、減號，最多 40 字")
        if (root / "outputs" / "maps" / name / "map.npz").exists():
            raise ValueError(f"地圖 {name} 已經有了，換一個名稱")
        env.update(MAP_SAVE=str(root / "outputs" / "maps" / name), RUN_NAME=f"new_{name}",
                   AUTO="1")   # 143：建圖圈可以用看畫面自動駕駛代替搖桿（待命，按了才開）
    elif mode == "load":
        if name not in maps:
            raise ValueError("沒有這張地圖")
        stamp = datetime.datetime.now().strftime("%m%d_%H%M%S")
        base = re.sub(r"_scan_\d{4}_\d{6}$", "", name)
        env.update(MAP_LOAD=str(maps[name]), RUN_NAME=f"nav_{name}",
                   MAP_SCAN_SAVE=str(root / "outputs" / "maps" / f"{base}_scan_{stamp}"))   # 補掃過才會產生
    else:
        raise ValueError("mode 要是 new、load 或 auto")
    return env


class Runner:
    def __init__(self, replay: str, drive_port: int = 8446):
        self.replay, self.drive_port = replay, drive_port
        self.procs: list[subprocess.Popen] = []
        self.log: Path | None = None
        self.mode = self.name = None

    def running(self) -> bool:
        return bool(self.procs) and self.procs[0].poll() is None

    def start(self, mode: str, name: str, esp32_ip: str) -> None:
        if self.running():
            raise ValueError("已經在跑了，先按停止")
        extra = start_env(mode, name, esp32_ip, find_maps(ROOT), ROOT, self.replay)
        self.stop()
        logs = ROOT / "outputs" / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log = logs / f"launcher_{stamp}.log"
        env = {**os.environ, **extra}
        spawn = lambda cmd, log, e: subprocess.Popen(cmd, cwd=ROOT, env=e, stdin=subprocess.DEVNULL, stdout=log.open("w"),
                                                    stderr=subprocess.STDOUT, start_new_session=True)
        self.procs = [spawn(["bash", "scripts/run_real.sh"], self.log, env),
                      spawn([sys.executable, "hw/teleop_web.py", "--port", str(self.drive_port),
                             "--host", "127.0.0.1" if self.replay else "0.0.0.0",
                             # 只錄影模式沒有 vio_guard 轉送，搖桿要直接發 /cmd_vel
                             *(["--topic", "/cmd_vel"] if mode == "auto" else [])], logs / f"launcher_teleop_{stamp}.log",
                            {**env, "ROS_DOMAIN_ID": extra["REAL_DOMAIN_ID"]})]
        self.mode, self.name = mode, name
        if not self.replay:
            (ROOT / "outputs" / "launcher.json").write_text(json.dumps({"esp32_ip": esp32_ip}))

    def stop(self) -> None:
        for p in self.procs:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)    # run_real 的 trap 會收掉它開的其他程式
        end = time.time() + 20
        for p in self.procs:
            try:
                p.wait(max(0.1, end - time.time()))
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
        self.procs = []

    def status(self) -> dict:
        run = phase = None
        if self.log and self.log.exists():
            text = self.log.read_text(errors="replace")
            m = re.search(r"輸出目錄：(\S+)", text)
            run = Path(m.group(1)) if m else None
            if run and (run / "phase").exists():
                phase = (run / "phase").read_text().strip() or None
        running = self.running()
        error = ""
        if self.procs and not running and self.log:
            error = "\n".join(self.log.read_text(errors="replace").strip().splitlines()[-6:])
        try:
            esp = json.loads((ROOT / "outputs" / "launcher.json").read_text())["esp32_ip"]
        except Exception:
            esp = ""
        text = PHASES.get(phase, phase)
        if self.mode == "auto":
            ready = self.log is not None and self.log.exists() and "錄影中" in self.log.read_text(errors="replace")
            text = "到下面遙控畫面按「開始自動駕駛」" if ready else "啟動中：手機開「① 手機」連結按開始"
        return {"running": running, "mode": self.mode, "name": self.name, "phase": phase if running else None,
                "text": text if running else ("已結束" if self.procs else "尚未啟動"), "error": error,
                "maps": list(find_maps(ROOT)), "esp32_ip": esp, "replay": bool(self.replay), "drive_port": self.drive_port,
                "default_name": datetime.datetime.now().strftime("map_%m%d_%H%M")}


def make_app(runner: Runner):
    import asyncio

    import cv2
    from aiohttp import web

    async def command(request, fn):
        # 只收 application/json：別的網站的表單送不進來（跨來源的 json 要先過 preflight，這裡沒有開）
        if request.content_type != "application/json":
            return web.json_response({"error": "要用 application/json"}, status=415)
        try:
            body = await request.json()
            await asyncio.get_running_loop().run_in_executor(None, fn, body)
        except (ValueError, KeyError, TypeError) as e:
            return web.json_response({"error": str(e)}, status=400)
        return web.json_response({"ok": True})

    async def start(request):
        return await command(request, lambda b: runner.start(str(b["mode"]), str(b["name"]), str(b.get("esp32_ip", ""))))

    async def stop(request):
        return await command(request, lambda _b: runner.stop())

    async def preview(request):
        maps = find_maps(ROOT)
        name = request.match_info["name"]
        if name not in maps:
            raise web.HTTPNotFound()
        ok, png = cv2.imencode(".png", map_image(maps[name] / "map.npz"))
        return web.Response(body=png.tobytes(), content_type="image/png")

    app = web.Application()
    app.router.add_get("/", lambda r: web.FileResponse(ROOT / "hw" / "static" / "launcher.html"))
    app.router.add_get("/api/status", lambda r: web.json_response(runner.status()))
    app.router.add_post("/api/start", start)
    app.router.add_post("/api/stop", stop)
    app.router.add_get("/maps/{name}.png", preview)

    async def shutdown(_app):
        runner.stop()
    app.on_shutdown.append(shutdown)
    return app


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8440)
    ap.add_argument("--replay", default="", help="實車錄影的 bag 目錄：不接硬體跑流程")
    ap.add_argument("--drive-port", type=int, default=8446, help="遙控網頁的埠")
    args = ap.parse_args()
    from aiohttp import web
    for ip in subprocess.run(["hostname", "-I"], capture_output=True, text=True).stdout.split():
        if ":" not in ip:
            print(f"啟動頁：http://{ip}:{args.port}", flush=True)
    web.run_app(make_app(Runner(args.replay, args.drive_port)), port=args.port, print=None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
