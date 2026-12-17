"""網頁遙控（更新紀錄 070）：瀏覽器開 http://<電腦 IP>:8445，用虛擬搖桿或鍵盤開車，同時看手機鏡頭的即時畫面。

和 hw/teleop_key.py 一樣發布 Twist 到 --topic：預設 /cmd_vel_teleop（經過 vio_guard，094 前是 /cmd_vel_safe），只錄影模式（RECORD_ONLY=1）給 /cmd_vel。
手機夾在車上，所以這個網頁是給另一台裝置（電腦、另一支手機）開的；不需要相機權限，用 http 就好。

安全：
  - 網頁按住搖桿 / 按鍵時每 100 ms 送一次指令；伺服器 --deadman-s 內沒收到新指令就送 0，網頁斷線也立刻送 0
  - 沒在遙控時不發布（指令歸零後再送 QUIET_AFTER_S 秒的 0 就停）：閒置的網頁一直送 0 會蓋掉導航（072；vio_guard 平常兩個 topic 都轉發）
  - 導航中接手：推搖桿 / 按鍵 / 按停車時取消 Nav2 的所有目標（/navigate_to_pose/_action/cancel_goal），改由網頁控制（072）
  - 同時只給一台裝置開車：別的 IP 連進來會被拒絕（網頁顯示原因），同一個 IP 重連就取代舊連線
  - 速度限制在 --max-v / --max-w 以內（網頁的滑桿只能調低）

自動駕駛（drive/auto_drive.py，073）：網頁按「開始自動駕駛」後，每 50 ms 發布 /auto_drive/enable true（網頁斷線就不再送，
自動駕駛 0.5 s 後停車）；推搖桿 / 按鍵 / 按停車 / 切到別的分頁 → 立刻送 false、改回手動。開始時遙控這邊馬上停止發布 /cmd_vel，
不和自動駕駛搶。/auto_drive/status 轉給網頁顯示（模型判斷、前方距離、剩餘時間）；自動駕駛回報時間到時按鈕自己恢復。

畫面：訂閱 /camera/image_raw，縮成 320×240、JPEG 傳給網頁（--preview-hz，0 表示不傳）。
深度（156）：同時訂閱 /camera/depth_est（depth/live_depth_node.py），上色後和原圖並排；二進位訊息開頭多一個 b"D" 和相機畫面區分。
導航儀表板（hw/nav_dashboard.py，101）：地圖、車子位姿、路線、流程階段、VIO 狀態每 0.5 s 傳給網頁；網頁點地圖送目標
（/sim/goal_arrow → nav/goal_marker.py）、按「建圖圈完成」送 /app/command（run_real 等同按 Enter）。--no-dashboard 關掉。

  pixi run python hw/teleop_web.py [--topic /cmd_vel_teleop] [--port 8445] [--max-v 0.25] [--max-w 0.8]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import threading
import time
from pathlib import Path

from aiohttp import WSMsgType, web

HERE = Path(__file__).resolve().parent
DEPTH_NEAR_M, DEPTH_FAR_M = 0.2, 4.0    # 上色範圍（只影響顯示）：紅 = 近、藍 = 遠，超出的用兩端的顏色


def depth_jpeg(msg) -> bytes | None:
    """32FC1 深度影像 → 320×240 彩色 JPEG；沒有有效距離的像素是黑色。"""
    import cv2
    import numpy as np
    d = np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.width)
    d = cv2.resize(d, (320, 240), interpolation=cv2.INTER_NEAREST)
    valid = np.isfinite(d) & (d > 0)
    near = 1.0 - (np.clip(np.where(valid, d, DEPTH_FAR_M), DEPTH_NEAR_M, DEPTH_FAR_M) - DEPTH_NEAR_M) / (DEPTH_FAR_M - DEPTH_NEAR_M)
    color = cv2.applyColorMap((near * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    color[~valid] = 0
    ok, jpg = cv2.imencode(".jpg", color, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return jpg.tobytes() if ok else None


class DriveState:
    """網頁送來的 (v, w)：限制在最高速度內，deadman_s 內沒有新指令就歸 0。"""

    def __init__(self, max_v: float, max_w: float, deadman_s: float = 0.5):
        self.max_v, self.max_w, self.deadman = max_v, max_w, deadman_s
        self.v = self.w = 0.0
        self.t = -1e9

    def set(self, v: float, w: float, now: float) -> None:
        self.v = max(-self.max_v, min(self.max_v, float(v)))
        self.w = max(-self.max_w, min(self.max_w, float(w)))
        self.t = now

    def stop(self) -> None:
        self.v = self.w = 0.0

    def command(self, now: float) -> tuple[float, float]:
        if now - self.t > self.deadman:
            self.stop()
        return self.v, self.w


class Locator:
    """開機定位的自動原地轉（147）：轉一小段、停著讓 relocalizer 認畫面，重複；超過 LIMIT_S 自己停。
    秒數和角速度沒有量測依據（角速度在 vio_guard manual 恢復的 0.5 rad/s 上限內）。"""
    W, TURN_S, PAUSE_S, LIMIT_S = 0.4, 1.5, 4.0, 150.0

    def __init__(self):
        self.t0 = None

    def start(self, now: float) -> None:
        self.t0 = now

    def stop(self) -> None:
        self.t0 = None

    @property
    def on(self) -> bool:
        return self.t0 is not None

    def turn(self, now: float) -> float | None:
        """現在要送的角速度（停著看的時候是 0）；沒開或時間到回傳 None。"""
        if self.t0 is None or now - self.t0 >= self.LIMIT_S:
            return None
        return self.W if (now - self.t0) % (self.TURN_S + self.PAUSE_S) < self.TURN_S else 0.0


class TeleopWeb:
    QUIET_AFTER_S = 1.0     # 指令歸零後再送這麼久的 0（確保停車），之後不發布，不跟 Nav2 搶（072）
    CANCEL_EVERY_S = 1.0    # 取消導航最多每秒一次

    def __init__(self, node, topic: str, max_v: float, max_w: float, deadman_s: float = 0.5, preview_hz: float = 5.0,
                 dashboard=None):
        from action_msgs.srv import CancelGoal
        from geometry_msgs.msg import Twist
        from sensor_msgs.msg import Image
        from std_msgs.msg import Bool, String
        self.Twist, self.Bool = Twist, Bool
        self.CancelGoal = CancelGoal
        self.cancel_cli = node.create_client(CancelGoal, "/navigate_to_pose/_action/cancel_goal")
        self.last_active = -1e9     # 最後一次送非 0 指令的時間
        self.last_cancel = -1e9
        self.manual_driving = False   # 正在推搖桿 / 按鍵（cancel_nav 只在開始推的那一下）
        self.node = node
        self.pub = node.create_publisher(Twist, topic, 10)
        self.topic = topic
        self.state = DriveState(max_v, max_w, deadman_s)
        self.preview_hz = preview_hz
        self.active = None      # (WebSocketResponse, IP)：目前開車的網頁
        self.frame = None       # 最新的 /camera/image_raw（rclpy 執行緒寫入）
        self.frame_seq = 0
        self.depth = None       # 最新的 /camera/depth_est
        self.depth_seq = 0
        if preview_hz > 0:
            from rclpy.qos import qos_profile_sensor_data
            node.create_subscription(Image, "/camera/image_raw", self.on_image, 2)
            node.create_subscription(Image, "/camera/depth_est", self.on_depth, qos_profile_sensor_data)
        self.locator = Locator()            # 開機定位的自動原地轉
        self.auto = False                   # 網頁有沒有按開始自動駕駛
        self.auto_pub = node.create_publisher(Bool, "/auto_drive/enable", 10)
        self.auto_status = None             # 最新的 /auto_drive/status（JSON 字串，rclpy 執行緒寫入）
        self.auto_status_t = -1e9
        self.auto_on_t = -1e9               # 最近一次按開始的時間（之前收到的「時間到」不算）
        node.create_subscription(String, "/auto_drive/status", self.on_auto_status, 10)
        self.dashboard = dashboard          # NavDashboard 或 None
        self.map_sent = {}                  # 每個連線已送過的地圖序號
        self.cost_sent, self.cost_sent_t = {}, -1e9   # global costmap 已送的序號、時間

    def on_auto_status(self, msg) -> None:
        self.auto_status, self.auto_status_t = msg.data, time.monotonic()

    def set_auto(self, on: bool) -> None:
        """開 / 關自動駕駛，馬上發布一次。開的時候遙控這邊停止發布 /cmd_vel（不送放開後那 1 秒的 0），不跟自動駕駛搶。"""
        on = on and self.auto_allowed()
        if on:
            self.state.stop()
            self.last_active = -1e9
            if not self.auto:
                self.auto_on_t = time.monotonic()
        if on != self.auto:
            self.node.get_logger().info(f"自動駕駛：{'開始' if on else '關閉'}")
        self.auto = on
        self.auto_pub.publish(self.Bool(data=on))

    def locate_allowed(self) -> bool:
        """載入地圖開機定位中，或已經有地圖、VIO 失效重新定位中（159）能自動原地轉。"""
        d = self.dashboard
        return d is not None and (d.phase == "boot_localizing" or (
            d.guard == "recovering" and d.phase in ("navigating", "navigating_loaded", "exploring", "review")))

    async def locate_off(self, ws, text: str) -> None:
        self.locator.stop()
        self.state.stop()
        self.publish(time.monotonic(), force=True)
        if ws is not None:
            try:
                await ws.send_str(json.dumps({"type": "locate_state", "on": False}))
                await ws.send_str(json.dumps({"type": "info", "text": text}))
            except ConnectionResetError:
                pass

    def auto_allowed(self) -> bool:
        """有流程狀態時只有建圖圈能自動駕駛（143）：導航 / 補掃 / 存檔中它會和 Nav2 搶車。沒有流程狀態（只錄影）照舊。"""
        return self.dashboard is None or self.dashboard.phase in (None, "mapping")

    def on_image(self, msg) -> None:
        self.frame, self.frame_seq = msg, self.frame_seq + 1

    def on_depth(self, msg) -> None:
        self.depth, self.depth_seq = msg, self.depth_seq + 1

    def admit(self, remote: str) -> str:
        """新連線怎麼處理：new（沒有人在開）、replace（同一個 IP 重連）、reject（別台裝置正在開）。"""
        if self.active is None:
            return "new"
        return "replace" if self.active[1] == remote else "reject"

    def publish(self, now: float, force: bool = False) -> tuple[float, float] | None:
        """發布目前的指令；沒在遙控（歸零超過 QUIET_AFTER_S）時不發布、回傳 None。force：一定發布（斷線、結束時送 0）。"""
        v, w = self.state.command(now)
        if v or w:
            self.last_active = now
        elif not force and now - self.last_active > self.QUIET_AFTER_S:
            return None
        msg = self.Twist()
        msg.linear.x, msg.angular.z = v, w
        self.pub.publish(msg)
        return v, w

    def cancel_nav(self, now: float) -> bool:
        """取消 Nav2 的所有目標（goal_id 全 0、時間 0 = 全部）；Nav2 沒開時什麼都不做。"""
        if self.dashboard is not None:
            self.dashboard.command("drop_goal")     # VIO 恢復中記著、要重送的目標（goal_marker）
        # 自動補掃中只取消目標沒有用（探索會接著送下一個、原地轉也不是 Nav2 目標），要另外叫 run_real 結束探索
        if self.dashboard is not None and self.dashboard.phase in ("exploring", "review", "navigating_loaded"):   # 後兩個：剛按補掃、階段還沒更新
            self.dashboard.command("stop_explore")
        if now - self.last_cancel < self.CANCEL_EVERY_S or not self.cancel_cli.service_is_ready():
            return False
        self.last_cancel = now
        self.cancel_cli.call_async(self.CancelGoal.Request())
        self.node.get_logger().info("網頁接手：已要求 Nav2 取消目前的目標")
        return True

    async def websocket(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=2.0)   # 網頁沒回應 2 秒就當斷線（手機鎖螢幕、WiFi 斷）
        await ws.prepare(request)
        action = self.admit(request.remote)
        if action == "reject":
            self.node.get_logger().warn(f"拒絕 {request.remote}：{self.active[1]} 正在開車")
            await ws.send_str(json.dumps({"type": "busy", "active": self.active[1]}))
            await ws.close()
            return ws
        if action == "replace":
            await self.active[0].close()
        self.active = (ws, request.remote)
        self.state.stop()
        self.node.get_logger().info(f"遙控網頁已連線：{request.remote}")
        await ws.send_str(json.dumps({"type": "hello", "topic": self.topic, "max_v": self.state.max_v,
                                      "max_w": self.state.max_w, "preview": self.preview_hz > 0,
                                      "dashboard": self.dashboard is not None}))
        try:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                m = json.loads(msg.data)
                now = time.monotonic()
                if m.get("type") == "cmd":
                    v, w = m.get("v", 0.0), m.get("w", 0.0)
                    if self.locator.on:
                        if not (v or w):        # 放開搖桿時的 0 不打斷自動原地轉
                            continue
                        await self.locate_off(ws, "手動接手：自動認位置已停止")
                    self.state.set(v, w, now)
                    if self.state.v or self.state.w:
                        if self.auto:
                            await self.auto_off(ws, "手動接手：自動駕駛已關閉")
                        # 只在「停著 → 開始推」時取消一次；一直推著不再重送（websim 12-09：每秒一次，連送 97 次）
                        if not self.manual_driving and self.cancel_nav(now):
                            await ws.send_str(json.dumps({"type": "info", "text": "已取消導航目標，改由網頁控制"}))
                        self.manual_driving = True
                    else:
                        self.manual_driving = False
                elif m.get("type") == "stop":
                    if self.locator.on:
                        await self.locate_off(ws, "已停車：自動認位置已停止")
                    self.state.stop()
                    self.manual_driving = False
                    self.last_active = now          # 再送 QUIET_AFTER_S 秒的 0
                    if self.auto:
                        await self.auto_off(ws, "已停車：自動駕駛已關閉")
                    if self.cancel_nav(now):
                        await ws.send_str(json.dumps({"type": "info", "text": "已取消導航目標"}))
                elif m.get("type") == "locate":
                    if m.get("on") and self.locate_allowed():
                        self.cancel_nav(now)    # 中斷的目標不要在定位回來後自己繼續開
                        self.locator.start(now)
                        await ws.send_str(json.dumps({"type": "locate_state", "on": True}))
                    else:
                        await self.locate_off(ws, "只有定位中能自動認位置" if m.get("on") else "自動認位置已停止")
                elif m.get("type") == "auto":
                    if m.get("on") and not self.auto_allowed():
                        await self.auto_off(ws, "只有建圖階段能用自動駕駛")
                    elif m.get("on"):
                        self.set_auto(True)
                        await ws.send_str(json.dumps({"type": "auto_state", "on": True}))
                    else:
                        await self.auto_off(ws, "自動駕駛已關閉")
                elif m.get("type") == "goal" and self.dashboard is not None:
                    text = self.dashboard.send_goal(float(m["x"]), float(m["y"]))
                    await ws.send_str(json.dumps({"type": "info", "text": text}))
                elif m.get("type") == "app_cmd" and self.dashboard is not None:
                    await ws.send_str(json.dumps({"type": "info", "text": self.dashboard.command(str(m.get("cmd")))}))
        finally:
            if self.active and self.active[0] is ws:
                self.active = None
                self.locator.stop()
                self.state.stop()
                self.set_auto(False)
                self.publish(time.monotonic(), force=True)
            self.node.get_logger().info(f"遙控網頁已斷線：{request.remote}（已停車）")
        return ws

    async def auto_off(self, ws, text: str) -> None:
        self.set_auto(False)
        await ws.send_str(json.dumps({"type": "auto_state", "on": False}))
        await ws.send_str(json.dumps({"type": "info", "text": text}))

    async def publish_loop(self, rate_hz: float = 20.0) -> None:
        while True:
            if self.auto and not self.auto_allowed():   # 按了「建圖圈完成」等階段改變
                self.set_auto(False)
                self.state.stop()
                self.publish(time.monotonic(), force=True)
                if self.active is not None:
                    try:
                        await self.active[0].send_str(json.dumps({"type": "auto_state", "on": False}))
                    except ConnectionResetError:
                        pass
            # 165：不限時之後，VIO 失效要關掉自動駕駛，不能等定位回來又自己開
            if self.auto and self.dashboard is not None and self.dashboard.guard == "recovering":
                self.set_auto(False)
                if self.active is not None:
                    try:
                        await self.auto_off(self.active[0], "VIO 失效：自動駕駛已關閉")
                    except ConnectionResetError:
                        pass
            if self.locator.on:
                now = time.monotonic()
                ws = self.active[0] if self.active is not None else None
                w = self.locator.turn(now)
                if not self.locate_allowed():   # 定位到了，階段改變
                    await self.locate_off(ws, "定位完成，停車")
                elif w is None:
                    await self.locate_off(ws, f"轉了 {Locator.LIMIT_S:.0f} 秒還沒認出位置：手動開到別的地方再按一次")
                else:
                    self.state.set(0.0, w, now)
            self.publish(time.monotonic())
            if self.active is not None:     # 有網頁連著才送（斷線就不送，自動駕駛 0.5 s 後自己停）
                self.auto_pub.publish(self.Bool(data=self.auto))
            await asyncio.sleep(1.0 / rate_hz)

    async def auto_status_loop(self, rate_hz: float = 5.0) -> None:
        """把自動駕駛的狀態轉給網頁；自動駕駛回報時間到（done）時把按鈕改回「開始」。"""
        while True:
            await asyncio.sleep(1.0 / rate_hz)
            if self.active is None or self.auto_status is None:
                continue
            ws = self.active[0]
            try:
                st = json.loads(self.auto_status)
                await ws.send_str(json.dumps({"type": "auto_status", "status": st, "on": self.auto,
                                              "age": round(time.monotonic() - self.auto_status_t, 1)}))
                if self.auto and st.get("state") == "done" and self.auto_status_t > self.auto_on_t + 0.1:
                    lap = {"explored": "灰色區域掃完了，已停車。確認車子回到出發點、車頭方向相同後按「建圖圈完成」",
                           "start": "繞一圈回到出發點，已停車。車頭轉回出發方向後按「建圖圈完成」",
                           "contact": "回到開始貼牆的地方（繞了一圈），已停車。手動開回出發點後按「建圖圈完成」"}
                    await self.auto_off(ws, lap.get(st.get("lap"), "自動駕駛時間到，已停車"))
            except ConnectionResetError:
                pass

    async def dashboard_loop(self, rate_hz: float = 2.0) -> None:
        """地圖（改了才送）與導航狀態轉給目前開車的網頁。"""
        while True:
            await asyncio.sleep(1.0 / rate_hz)
            if self.active is None or self.dashboard is None:
                continue
            ws = self.active[0]
            try:
                await ws.send_str(json.dumps(self.dashboard.status_message()))
                if self.map_sent.get(id(ws)) != self.dashboard.grid_seq:
                    mm = self.dashboard.map_message()
                    if mm is not None:
                        self.map_sent = {id(ws): mm[0]}
                        await ws.send_str(json.dumps(mm[1]))
                # global costmap（會撞的範圍）：改了才送，最多每 2 秒一次（Nav2 約 1 Hz 整張重發）
                now = time.monotonic()
                if self.cost_sent.get(id(ws)) != self.dashboard.costmap_seq and now - self.cost_sent_t >= 2.0:
                    cm = self.dashboard.costmap_message()
                    if cm is not None:
                        self.cost_sent, self.cost_sent_t = {id(ws): cm[0]}, now
                        await ws.send_str(json.dumps(cm[1]))
            except ConnectionResetError:
                pass

    async def preview_loop(self) -> None:
        import cv2
        import numpy as np
        last = last_depth = 0
        while True:
            await asyncio.sleep(1.0 / self.preview_hz)
            if self.active is None:
                continue
            out = []
            msg, seq = self.frame, self.frame_seq
            if msg is not None and seq != last:
                last = seq
                img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, : msg.width * 3].reshape(msg.height, msg.width, 3)
                ok, jpg = cv2.imencode(".jpg", cv2.resize(img, (320, 240)), [cv2.IMWRITE_JPEG_QUALITY, 60])
                if ok:
                    out.append(jpg.tobytes())
            msg, seq = self.depth, self.depth_seq
            if msg is not None and seq != last_depth:
                last_depth = seq
                jpg = depth_jpeg(msg)
                if jpg:
                    out.append(b"D" + jpg)
            for data in out:
                if self.active is not None:
                    try:
                        await self.active[0].send_bytes(data)
                    except ConnectionResetError:
                        pass


def local_ips() -> list[str]:
    out = subprocess.run(["hostname", "-I"], capture_output=True, text=True).stdout.split()
    return [ip for ip in out if ":" not in ip] or ["127.0.0.1"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--topic", default="/cmd_vel_teleop")
    parser.add_argument("--port", type=int, default=8445)
    parser.add_argument("--host", default="0.0.0.0", help="127.0.0.1 = 只接受這台電腦（重播測試用）")
    parser.add_argument("--max-v", type=float, default=0.25, help="m/s")
    parser.add_argument("--max-w", type=float, default=0.8, help="rad/s")
    parser.add_argument("--deadman-s", type=float, default=0.5)
    parser.add_argument("--preview-hz", type=float, default=5.0, help="傳給網頁的畫面頻率，0 表示不傳")
    parser.add_argument("--no-dashboard", action="store_true", help="不傳地圖 / 導航狀態（只錄影模式用不到）")
    args = parser.parse_args()

    import rclpy
    import rclpy.executors
    rclpy.init()
    node = rclpy.create_node("teleop_web")
    dashboard = None
    if not args.no_dashboard:
        from nav_dashboard import NavDashboard
        dashboard = NavDashboard(node)
    teleop = TeleopWeb(node, args.topic, args.max_v, args.max_w, args.deadman_s, args.preview_hz, dashboard)
    # 收畫面；發布在 asyncio 這邊。用自己的 executor，結束時先停 spin 再 join：
    # daemon 執行緒還在 C++ spin 裡就結束直譯器會 "terminate called without an active exception"（113）
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()
    app = web.Application()
    app.router.add_get("/", lambda r: web.FileResponse(HERE / "static" / "teleop.html"))
    app.router.add_get("/ws", teleop.websocket)
    for ip in local_ips():
        node.get_logger().info(f"遙控網頁：http://{ip}:{args.port}（發布到 {args.topic}）")

    async def run() -> None:
        runner = web.AppRunner(app)
        await runner.setup()
        await web.TCPSite(runner, args.host, args.port).start()
        tasks = [teleop.publish_loop(), teleop.auto_status_loop()] + ([teleop.preview_loop()] if args.preview_hz > 0 else []) \
            + ([teleop.dashboard_loop()] if dashboard is not None else [])
        await asyncio.gather(*tasks)

    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass
    finally:
        teleop.state.stop()
        try:
            teleop.publish(time.monotonic(), force=True)   # 停車指令；Ctrl+C 時 context 可能已關
        except Exception:
            pass
        executor.shutdown(timeout_sec=1.0)
        spin_thread.join(timeout=2.0)
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
