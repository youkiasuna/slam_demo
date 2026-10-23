"""手機串流端對端檢查（不需要手機）：模擬一支時鐘差 1000 秒、網路有延遲的手機，
連上 phone_bridge 送 IMU 與影像，檢查 ROS 收到的頻率與時間戳校正。

用法（先另開一個終端跑 python phone/phone_bridge.py --port 8443）：
  python tools/phone_e2e_check.py --url wss://127.0.0.1:8443/ws --seconds 8
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import ssl
import struct
import threading
import time

import cv2
import numpy as np
import rclpy
from aiohttp import ClientSession
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, Imu

PHONE_CLOCK_OFFSET_S = -1000.0   # 手機時鐘 = 電腦時鐘 − 1000 s


def phone_ms(host_s: float) -> float:
    return (host_s + PHONE_CLOCK_OFFSET_S) * 1000.0


async def fake_phone(url: str, seconds: float, latency_s: float, results: dict) -> None:
    ctx = ssl.create_default_context()
    ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE
    img = (np.random.default_rng(0).random((480, 640, 3)) * 255).astype(np.uint8)
    jpeg = cv2.imencode(".jpg", img)[1].tobytes()
    async with ClientSession() as session:
        async with session.ws_connect(url, ssl=ctx if url.startswith("wss") else None, max_msg_size=0) as ws:
            async def receiver():
                async for msg in ws:
                    m = json.loads(msg.data)
                    if m["type"] == "pong":
                        await asyncio.sleep(latency_s * random.uniform(0.5, 1.5))   # 回程延遲
                        await ws.send_str(json.dumps({"type": "sync", "t0": m["t0"], "t1": phone_ms(time.time()), "ts": m["ts"]}))
            recv = asyncio.create_task(receiver())
            start = time.time()
            next_ping = next_frame = start
            imu_batch, imu_t = [], start
            sent_frames = []
            while time.time() - start < seconds:
                now = time.time()
                if now >= next_ping:
                    await ws.send_str(json.dumps({"type": "ping", "t0": phone_ms(now)}))
                    next_ping += 0.5
                while imu_t <= now:   # 200 Hz IMU
                    imu_batch.append([phone_ms(imu_t), 0.0, 9.81, 0.0, 0.01, 0.0, 0.0])
                    imu_t += 0.005
                if len(imu_batch) >= 4:
                    await ws.send_str(json.dumps({"type": "imu", "samples": imu_batch}))
                    imu_batch = []
                if now >= next_frame:   # 20 Hz 影像
                    await ws.send_bytes(struct.pack("<dII", phone_ms(now), 640, 480) + jpeg)
                    sent_frames.append(now)
                    next_frame += 0.05
                await asyncio.sleep(0.002)
            results["sent_frames"] = sent_frames
            recv.cancel()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="wss://127.0.0.1:8443/ws")
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--latency", type=float, default=0.01, help="模擬單程網路延遲（秒）")
    args = parser.parse_args()
    rclpy.init()
    node = rclpy.create_node("phone_e2e_check")
    got = {"image": [], "imu": []}
    node.create_subscription(Image, "/camera/image_raw", lambda m: got["image"].append(m.header.stamp), 50)
    node.create_subscription(Imu, "/imu/data", lambda m: got["imu"].append(m.header.stamp), qos_profile_sensor_data)
    spin = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin.start()
    results: dict = {}
    asyncio.run(fake_phone(args.url, args.seconds, args.latency, results))
    time.sleep(1.0)
    to_s = lambda st: st.sec + st.nanosec * 1e-9
    img_t = np.array([to_s(s) for s in got["image"]])
    imu_t = np.array([to_s(s) for s in got["imu"]])
    sent = np.array(results["sent_frames"])
    # 影像時間戳應該等於「模擬手機拍攝時的電腦時間」，誤差來自時鐘偏移估計
    n = min(len(img_t), len(sent))
    err_ms = 1000 * np.abs(img_t[-n:] - sent[-n:]) if n else np.array([np.nan])
    report = {
        "images": int(len(img_t)), "imu": int(len(imu_t)),
        "image_rate_hz": float((len(img_t) - 1) / (img_t[-1] - img_t[0])) if len(img_t) > 1 else 0.0,
        "imu_rate_hz": float((len(imu_t) - 1) / (imu_t[-1] - imu_t[0])) if len(imu_t) > 1 else 0.0,
        "image_stamp_error_ms_p50": float(np.median(err_ms)), "image_stamp_error_ms_max": float(np.max(err_ms)),
        "imu_monotonic": bool(np.all(np.diff(imu_t) > 0)) if len(imu_t) > 1 else False,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    node.destroy_node()
    rclpy.try_shutdown()
    ok = report["images"] > 0 and report["image_stamp_error_ms_max"] < 3 * 1000 * args.latency + 5 and report["imu_monotonic"]
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
