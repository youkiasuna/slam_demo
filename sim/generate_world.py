"""產生可重現的 Gazebo 房間：差速車、單目相機（可選雙目）、MPU6050 等級的 IMU、帶紋理的牆面與地板。

同一個 seed 一定產生相同的障礙物與紋理。輸出：
  <output>.sdf   Gazebo 世界
  <output>.urdf  robot_state_publisher 用的機構描述（base_link / camera / imu 的固定 TF）
  <output>.json  場景清單：障礙物、資料收集路線、相機內參、IMU 噪聲參數
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TEMPLATE = ROOT / "templates" / "world.sdf"

ROOM_HALF_M = 4.0
WALL_INNER_M = ROOM_HALF_M - 0.1
CAMERA_XYZ = (0.18, 0.0, 0.16)
# 資料收集路線：沿牆內側繞一圈的矩形走廊；loop 版面不在走廊內放障礙物
LOOP_HALF_M = 2.8
LOOP_CORRIDOR_HALF_M = 0.7
# 障礙物之間至少留這麼寬，讓車（對角約 0.44 m）有機會穿過
OBSTACLE_GAP_M = 0.5

# 模擬 IMU 的連續噪聲密度：gyro 0.01 °/s/√Hz、accel 800 µg/√Hz（設定值，沒有量測依據；實車用 hw/calib_imu.py noise 量）；
# bias 為開機靜止校正後殘留的量（每次執行固定一個隨機值）。
# 模擬 IMU 前進軸的比例（量測 / 真實），寫進場景清單，OpenVINS 設定用它補償（kalibr 模型的 Ta；更新紀錄 026）。
# 物理步長 2.5 ms、/clock 不降頻時約 1.07（10/25 的錄影 1.061–1.079，b22 的 VIO 尺度也高估約 6%），
# 但導航模擬把 /clock 降到 100 Hz（025）後量到 0.995（b24_s3 的 IMU），所以導航用 1。
# 改物理步長或 /clock 時要重新量（scratchpad 的 imu_scale_check3.py，導航 bag 有錄 /imu/data）。
SIM_ACCEL_SCALE = (1.0, 1.0, 1.0)

MPU6050_NOISE = {
    "gyro_noise_density": 2 * math.radians(0.005),      # rad/s/√Hz
    "accel_noise_density": 2 * 400e-6 * 9.80665,         # m/s²/√Hz
    "gyro_bias_stddev": math.radians(0.2),               # rad/s
    "accel_bias_stddev": 0.1,                            # m/s²
}

IMU_MOUNTS = {
    # MPU6050 裝在 ESP32 上，ESP32 放在車身中央
    "chassis": (0.0, 0.0, 0.08),
    # 手機內建 IMU：和相機在同一個位置
    "phone": CAMERA_XYZ,
}


def _sub(parent: ET.Element, tag: str, text: str | None = None, **attrib: str) -> ET.Element:
    element = ET.SubElement(parent, tag, attrib)
    if text is not None:
        element.text = text
    return element


def _fmt(values) -> str:
    return " ".join(f"{v:.6g}" for v in values)


def imu_discrete_stddev(rate_hz: float) -> dict:
    """把連續噪聲密度換成 Gazebo 每筆樣本的標準差。"""
    root_rate = math.sqrt(rate_hz)
    return {
        "gyro_stddev": MPU6050_NOISE["gyro_noise_density"] * root_rate,
        "accel_stddev": MPU6050_NOISE["accel_noise_density"] * root_rate,
    }


def _configure_imu(world: ET.Element, rate_hz: float, mount: str) -> dict:
    sensor = world.find("./model[@name='rover']/link[@name='base_link']/sensor[@name='imu']")
    sensor.find("update_rate").text = f"{rate_hz:g}"
    sensor.find("pose").text = _fmt((*IMU_MOUNTS[mount], 0, 0, 0))
    discrete = imu_discrete_stddev(rate_hz)
    imu = _sub(sensor, "imu")
    for group, stddev, bias in (
        ("angular_velocity", discrete["gyro_stddev"], MPU6050_NOISE["gyro_bias_stddev"]),
        ("linear_acceleration", discrete["accel_stddev"], MPU6050_NOISE["accel_bias_stddev"]),
    ):
        block = _sub(imu, group)
        for axis in "xyz":
            noise = _sub(_sub(block, axis), "noise", type="gaussian")
            _sub(noise, "mean", "0")
            _sub(noise, "stddev", f"{stddev:.6g}")
            _sub(noise, "bias_mean", "0")
            _sub(noise, "bias_stddev", f"{bias:.6g}")
    return discrete


def _configure_camera(world: ET.Element, width: int, height: int, rate_hz: float,
                      hfov_rad: float, pitch_deg: float, with_depth: bool, depth_rate_hz: float,
                      camera_xyz=CAMERA_XYZ) -> dict:
    link = world.find("./model[@name='rover']/link[@name='camera_link']")
    link.find("pose").text = _fmt((*camera_xyz, 0, math.radians(pitch_deg), 0))
    for name in ("rgb_camera", "depth_camera"):
        sensor = link.find(f"sensor[@name='{name}']")
        if name == "depth_camera" and not with_depth:
            link.remove(sensor)
            continue
        sensor.find("update_rate").text = f"{rate_hz if name == 'rgb_camera' else depth_rate_hz:g}"
        camera = sensor.find("camera")
        camera.find("horizontal_fov").text = f"{hfov_rad:.6g}"
        camera.find("image/width").text = str(width)
        camera.find("image/height").text = str(height)
    fx = width / 2 / math.tan(hfov_rad / 2)
    return {"width": width, "height": height, "rate_hz": rate_hz,
            "fx": fx, "fy": fx, "cx": width / 2, "cy": height / 2,
            "horizontal_fov_rad": hfov_rad, "pitch_deg": pitch_deg}


def _add_right_camera(world: ET.Element, baseline_m: float) -> None:
    """雙目的右相機（更新紀錄 056）：複製已設定好的左相機（內參、頻率、噪聲相同），放在左相機右邊 baseline_m。
    camera_link 是 x 前、y 左，所以右相機在 y = −baseline。兩支相機在同一個物理步渲染，時間戳相同。"""
    link = world.find("./model[@name='rover']/link[@name='camera_link']")
    left = link.find("sensor[@name='rgb_camera']")
    right = copy.deepcopy(left)
    right.set("name", "rgb_camera_right")
    pose = ET.Element("pose")
    pose.text = _fmt((0, -baseline_m, 0, 0, 0, 0))
    right.insert(0, pose)
    right.find("topic").text = "/camera_right/image"
    right.find("gz_frame_id").text = "camera_right_optical_frame"
    link.insert(list(link).index(left) + 1, right)


MARKER_VISIBILITY_FLAG = 2            # 目標標記的 visual 用這個位元
SENSOR_VISIBILITY_MASK = 0xFFFFFFFF & ~MARKER_VISIBILITY_FLAG   # 機器人相機不畫有這個位元的 visual


def _add_goal_marker(world: ET.Element, xy) -> None:
    """互動模式的目標標記（更新紀錄 051、053）：紅色圓盤是目標位置、黃色箭頭是目標朝向（車頭方向）。
    Gazebo 畫面的「目標箭頭」外掛（sim/gui_plugins/goal_arrow）拉箭頭時把它移到目標的位姿，RViz 指定的目標也由
    nav/goal_marker.py 移過來，所以畫面上看得到目前的目標。沒有碰撞（車子開過去不會撞）、不受重力；visual 的
    visibility_flags 讓機器人的 RGB / 深度相機看不到它（相機的 visibility_mask 不含這個位元），不影響 SLAM 與避障。"""
    model = _sub(world, "model", name="goal_marker")
    _sub(model, "pose", _fmt((xy[0], xy[1], 0.004, 0, 0, 0)))
    link = _sub(model, "link", name="link")
    _sub(link, "gravity", "false")
    inertial = _sub(link, "inertial")
    _sub(inertial, "mass", "0.01")
    inertia = _sub(inertial, "inertia")
    for tag in ("ixx", "iyy", "izz"):
        _sub(inertia, tag, "1e-5")
    red, yellow = (0.9, 0.1, 0.1), (1.0, 0.85, 0.0)
    tip, bar, w = 0.6, 0.24, 0.08    # 箭頭長 0.6 m（整個房間的視角也看得到）、尖端兩支斜桿長 0.24、各 45°
    head = bar / 2 * math.sqrt(0.5)  # 斜桿中心離尖端的 x / y
    for name, geom, size, pose, rgba in (
            ("disk", "cylinder", (0.15, 0.006), (0, 0, 0, 0), red),
            ("shaft", "box", (tip - 0.02, w, 0.008), (tip / 2 - 0.01, 0, 0.004, 0), yellow),
            ("head_l", "box", (bar, w, 0.008), (tip - head, head, 0.004, 3 * math.pi / 4), yellow),
            ("head_r", "box", (bar, w, 0.008), (tip - head, -head, 0.004, -3 * math.pi / 4), yellow)):
        visual = _sub(link, "visual", name=name)
        _sub(visual, "pose", _fmt((*pose[:3], 0, 0, pose[3])))
        g = _sub(_sub(visual, "geometry"), geom)
        if geom == "cylinder":
            _sub(g, "radius", f"{size[0]:g}")
            _sub(g, "length", f"{size[1]:g}")
        else:
            _sub(g, "size", _fmt(size))
        material = _sub(visual, "material")
        _sub(material, "ambient", _fmt((*rgba, 1)))
        _sub(material, "diffuse", _fmt((*rgba, 1)))
        _sub(visual, "visibility_flags", str(MARKER_VISIBILITY_FLAG))
    for sensor in world.findall("./model[@name='rover']/link[@name='camera_link']/sensor"):
        camera = sensor.find("camera")
        if camera is not None:
            _sub(camera, "visibility_mask", str(SENSOR_VISIBILITY_MASK))


def _add_patch(link: ET.Element, name: str, pose, size, rgba) -> None:
    visual = _sub(link, "visual", name=name)
    _sub(visual, "pose", _fmt((*pose, 0, 0, 0)))
    _sub(_sub(_sub(visual, "geometry"), "box"), "size", _fmt(size))
    material = _sub(visual, "material")
    _sub(material, "ambient", _fmt((*rgba, 1)))
    _sub(material, "diffuse", _fmt((*rgba, 1)))


def _random_color(rng: random.Random) -> tuple[float, float, float]:
    # 混合深淺色，讓特徵點偵測器有足夠的對比
    if rng.random() < 0.5:
        level = rng.uniform(0.02, 0.25)
        return (level, level, level)
    return tuple(rng.uniform(0.05, 0.95) for _ in range(3))


def _add_texture(world: ET.Element, rng: random.Random, density: float = 1.0, keep_rng: random.Random | None = None,
                 room_half: float = ROOM_HALF_M) -> int:
    """在牆面與地板貼上不碰撞的色塊。素面場景會讓特徵點式 SLAM 跟丟。

    density < 1：每塊再以這個機率保留（用另一個亂數，位置和 density 1 完全相同，稀疏場景是密的子集；更新紀錄 059）。"""
    count = 0
    keep = (lambda: True) if density >= 1 else (lambda: keep_rng.random() < density)
    floor = world.find("./model[@name='floor']/link")
    step = 0.55
    inner = room_half - 0.1
    cells = int(2 * inner / step)
    for row in range(cells):
        for col in range(cells):
            if rng.random() < 0.35:
                continue
            x = -inner + (col + 0.5) * step + rng.uniform(-0.15, 0.15)
            y = -inner + (row + 0.5) * step + rng.uniform(-0.15, 0.15)
            size = (rng.uniform(0.06, 0.30), rng.uniform(0.06, 0.30), 0.004)
            color = _random_color(rng)
            if keep():
                _add_patch(floor, f"tex_{count:04d}", (x, y, 0.002), size, color)
                count += 1

    walls = (("wall_north", 1, -1), ("wall_south", 1, 1), ("wall_east", 0, -1), ("wall_west", 0, 1))
    for wall_name, normal_axis, inward in walls:
        link = world.find(f"./model[@name='{wall_name}']/link")
        cols = 18 if room_half == ROOM_HALF_M else int((2 * inner - 0.1) / 0.45) + 1   # 預設房間維持原本的 18 欄（同 seed 同紋理）
        for row in range(8):
            for col in range(cols):
                if rng.random() < 0.2:
                    continue
                along = -(inner - 0.05) + col * 0.45 + rng.uniform(-0.1, 0.1)
                height = -1.35 + row * 0.33 + rng.uniform(-0.06, 0.06)  # 牆中心在 z=1.5
                width, tall = rng.uniform(0.08, 0.38), rng.uniform(0.06, 0.26)
                if normal_axis == 1:
                    pose, size = (along, inward * 0.103, height), (width, 0.006, tall)
                else:
                    pose, size = (inward * 0.103, along, height), (0.006, width, tall)
                color = _random_color(rng)
                if keep():
                    _add_patch(link, f"tex_{count:04d}", pose, size, color)
                    count += 1
    return count


def _in_loop_corridor(x: float, y: float, sx: float, sy: float) -> bool:
    """障礙物（含尺寸）是否侵入資料收集路線的走廊。"""
    inner = LOOP_HALF_M - LOOP_CORRIDOR_HALF_M
    return abs(x) + sx / 2 > inner or abs(y) + sy / 2 > inner


def _place_obstacles(world: ET.Element, rng: random.Random, count: int, layout: str,
                     start_xy: tuple[float, float]) -> list[dict]:
    obstacles: list[dict] = []
    attempts = 0
    while len(obstacles) < count and attempts < count * 200 + 1:
        attempts += 1
        x, y = rng.uniform(-3.25, 3.25), rng.uniform(-3.25, 3.25)
        sx, sy, height = rng.uniform(0.3, 0.8), rng.uniform(0.3, 0.8), rng.uniform(0.35, 1.6)
        if layout == "loop" and _in_loop_corridor(x, y, sx, sy):
            continue
        if math.dist((x, y), start_xy) < 1.0:
            continue
        if any(abs(x - o["x"]) < (sx + o["sx"]) / 2 + OBSTACLE_GAP_M
               and abs(y - o["y"]) < (sy + o["sy"]) / 2 + OBSTACLE_GAP_M
               for o in obstacles):
            continue
        color = _random_color(rng)
        item = {"name": f"obstacle_{len(obstacles):02d}", "x": round(x, 3), "y": round(y, 3),
                "sx": round(sx, 3), "sy": round(sy, 3), "height": round(height, 3)}
        obstacles.append(item)
        _add_box(world, rng, item, color)
    if len(obstacles) != count:
        raise RuntimeError(f"只放得下 {len(obstacles)} / {count} 個障礙物")
    return obstacles


def _add_box(world: ET.Element, rng: random.Random, item: dict, color, patches_per_side: int = 2) -> None:
    """靜態方塊障礙物加四個側面的色塊（每面 patches_per_side 塊）。"""
    model = _sub(world, "model", name=item["name"])
    _sub(model, "static", "true")
    _sub(model, "pose", _fmt((item["x"], item["y"], item["height"] / 2, 0, 0, 0)))
    link = _sub(model, "link", name="link")
    box_size = _fmt((item["sx"], item["sy"], item["height"]))
    _sub(_sub(_sub(_sub(link, "collision", name="collision"), "geometry"), "box"), "size", box_size)
    visual = _sub(link, "visual", name="visual")
    _sub(_sub(_sub(visual, "geometry"), "box"), "size", box_size)
    material = _sub(visual, "material")
    _sub(material, "ambient", _fmt((*color, 1)))
    _sub(material, "diffuse", _fmt((*color, 1)))
    # 四個側面各貼兩塊色塊
    for side, (nx, ny) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
        for k in range(patches_per_side):
            z = rng.uniform(-item["height"] / 2 + 0.1, item["height"] / 2 - 0.1)
            along = rng.uniform(-0.3, 0.3) * (item["sy"] if nx else item["sx"])
            px = nx * (item["sx"] / 2 + 0.003) if nx else along
            py = ny * (item["sy"] / 2 + 0.003) if ny else along
            w = rng.uniform(0.06, 0.16)
            size = (0.004, w, w * rng.uniform(0.6, 1.5)) if nx else (w, 0.004, w * rng.uniform(0.6, 1.5))
            _add_patch(link, f"tex_{side}_{k}", (px, py, z), size, _random_color(rng))


REAL_WHEEL_INSET_M = 0.035   # 實車模式：輪子中心離車身前後緣（car.json 沒有輪子前後位置，這是假設）


def _set_room(world: ET.Element, room_half: float) -> None:
    """四面牆移到 ±room_half、長度跟著改；地板放大到牆外 1 m。"""
    length = 2 * room_half + 0.2
    for name, pose, size in (("wall_north", (0, room_half), (length, 0.2)), ("wall_south", (0, -room_half), (length, 0.2)),
                             ("wall_east", (room_half, 0), (0.2, length)), ("wall_west", (-room_half, 0), (0.2, length))):
        model = world.find(f"./model[@name='{name}']")
        model.find("pose").text = _fmt((*pose, 1.5, 0, 0, 0))
        for box in model.iter("box"):
            box.find("size").text = _fmt((*size, 3))
    for plane in world.find("./model[@name='floor']").iter("plane"):
        plane.find("size").text = _fmt((2 * room_half + 2, 2 * room_half + 2))


def _apply_real_car(world: ET.Element, car: dict, motor_gain: tuple[float, float]) -> dict:
    """模擬車換成實車的尺寸（hw/car.yaml → car.json）：車身照 footprint、輪半徑、相機與 IMU 位置；
    馬達比例 motor_gain = (直線, 原地轉)：實車實際速度 ÷ 指令（091 直線約 1.2、096 原地轉 1.46–1.80）。
    DiffDrive 用設定的輪徑、輪距把指令換成輪子轉速，設定值故意和實際不同就重現「走得比指令快」：
    輪徑設定 = 實際 ÷ 直線比例；輪距設定 = 實際 × 原地轉比例 ÷ 直線比例。回傳 base_link 座標的相機、IMU 位置。"""
    rover = world.find("./model[@name='rover']")
    fp = car["footprint"]
    x0, x1 = min(p[0] for p in fp), max(p[0] for p in fp)
    half_w = max(abs(p[1]) for p in fp)
    r = float(car["wheel_radius"])
    ground = float(car.get("base_height", r))          # 實車 base_link 離地高度
    rover.find("pose").text = _fmt((0, 0, r, 0, 0, 0))  # 模擬的 base_link 在輪軸高度
    lift = ground - r                                    # 實車量的「base_link 以上」換到模擬的 base_link
    base = rover.find("./link[@name='base_link']")
    for tag in ("collision", "visual"):
        el = base.find(f"{tag}[@name='chassis_{tag}']")
        el.find("pose").text = _fmt(((x0 + x1) / 2, 0, lift + 0.03, 0, 0, 0))
        el.find("geometry/box/size").text = _fmt((x1 - x0, 2 * half_w, 0.06))
    wheel_y = half_w - 0.0125                            # 輪子（寬 0.025）在車身範圍內
    wheel_x = {"front": x1 - REAL_WHEEL_INSET_M, "rear": x0 + REAL_WHEEL_INSET_M}
    for name in ("front_left_wheel", "front_right_wheel", "rear_left_wheel", "rear_right_wheel"):
        link = rover.find(f"./link[@name='{name}']")
        side = 1 if "left" in name else -1
        link.find("pose").text = _fmt((wheel_x[name.split("_")[0]], side * wheel_y, 0, 0, 0, 0))
        for cyl in link.iter("cylinder"):
            cyl.find("radius").text = f"{r:g}"
            cyl.find("length").text = "0.025"
    lin, ang = motor_gain
    dd = rover.find("./plugin[@name='gz::sim::systems::DiffDrive']")
    dd.find("wheel_separation").text = f"{2 * wheel_y * ang / lin:.4g}"
    dd.find("wheel_radius").text = f"{r / lin:.4g}"
    v_max = float(car.get("esp32", {}).get("max_wheel_speed", 0.33))
    dd.find("max_linear_velocity").text = f"{v_max:g}"
    dd.find("min_linear_velocity").text = f"{-v_max:g}"
    for wheel in rover.iter("wheel"):
        wheel.find("wheel_radius").text = f"{r:g}"
    cam = car["camera_xyz_in_base"]
    camera_xyz = (cam[0], cam[1], cam[2] + lift)
    imu = car["imu"]["xyz_in_base"]
    imu_xyz = (imu[0], imu[1], imu[2] + lift)
    return {"camera_xyz": camera_xyz, "imu_xyz": imu_xyz, "wheel_y": wheel_y, "wheel_x": wheel_x,
            "diff_drive": {"wheel_separation": 2 * wheel_y * ang / lin, "wheel_radius": r / lin}}


def _robot_urdf(imu_xyz, pitch_deg: float, stereo_baseline_m: float = 0.0, camera_xyz=CAMERA_XYZ) -> ET.ElementTree:
    robot = ET.Element("robot", name="rover")
    links = ["base_link", "camera_link", "camera_optical_frame", "imu_link"]
    if stereo_baseline_m > 0:
        links.append("camera_right_optical_frame")
    for name in links:
        _sub(robot, "link", name=name)
    joints = [
        ("camera_joint", "base_link", "camera_link", camera_xyz, (0, math.radians(pitch_deg), 0)),
        # REP 103 光學座標：z 朝前、x 朝右、y 朝下
        ("camera_optical_joint", "camera_link", "camera_optical_frame", (0, 0, 0),
         (-math.pi / 2, 0, -math.pi / 2)),
        ("imu_joint", "base_link", "imu_link", imu_xyz, (0, 0, 0)),
    ]
    if stereo_baseline_m > 0:
        joints.append(("camera_right_optical_joint", "camera_link", "camera_right_optical_frame",
                       (0, -stereo_baseline_m, 0), (-math.pi / 2, 0, -math.pi / 2)))
    for name, parent, child, xyz, rpy in joints:
        joint = _sub(robot, "joint", name=name, type="fixed")
        _sub(joint, "parent", link=parent)
        _sub(joint, "child", link=child)
        _sub(joint, "origin", xyz=_fmt(xyz), rpy=_fmt(rpy))
    return ET.ElementTree(robot)


def generate_world(output: Path, seed: int = 42, obstacles: int = 8, layout: str = "loop",
                   texture: bool = True, imu_mount: str = "chassis", imu_rate_hz: float = 200.0,
                   camera_width: int = 640, camera_height: int = 480, camera_rate_hz: float = 20.0,
                   camera_hfov_rad: float = 1.2, camera_pitch_deg: float = 0.0,
                   with_depth: bool = True, depth_rate_hz: float = 5.0,
                   start_xy_yaw: tuple[float, float, float] = (-LOOP_HALF_M, -LOOP_HALF_M, math.pi / 2),
                   goal_marker: bool = False, stereo_baseline_m: float = 0.0, texture_density: float = 1.0,
                   spawn_xy_yaw: tuple[float, float, float] | None = None, real: dict | None = None) -> dict:
    """real（110）：實際場地模式，sim/real_layout.py 的版面加 car.json，
    {"layout": ..., "car": ..., "motor_gain": (直線, 原地轉), "room_half": m, "source": {...}}。"""
    if layout not in ("loop", "random"):
        raise ValueError("layout 必須是 loop 或 random")
    if imu_mount not in IMU_MOUNTS:
        raise ValueError(f"imu_mount 必須是 {sorted(IMU_MOUNTS)} 之一")
    if not 0 <= obstacles <= 30:
        raise ValueError("obstacles 必須介於 0 到 30")
    if not (50 <= imu_rate_hz <= 1000 and 5 <= camera_rate_hz <= 60):
        raise ValueError("IMU 頻率需介於 50–1000 Hz，相機 5–60 Hz")
    room_half = real["room_half"] if real else ROOM_HALF_M
    if real:
        start_xy_yaw = tuple(real["layout"]["start"])
        layout = "loop"
    start_x, start_y, start_yaw = start_xy_yaw
    if max(abs(start_x), abs(start_y)) > room_half - 0.5:
        raise ValueError("出生點離牆至少 0.5 m")
    if not 0 <= stereo_baseline_m <= 0.3:
        raise ValueError("雙目基線需介於 0–0.3 m（0 表示單目）")

    tree = ET.parse(TEMPLATE)
    world = tree.getroot().find("world")
    rng = random.Random(seed)
    imu_discrete = _configure_imu(world, imu_rate_hz, imu_mount)
    camera_xyz, imu_xyz, car_info = CAMERA_XYZ, IMU_MOUNTS[imu_mount], None
    if real:
        _set_room(world, room_half)
        car_info = _apply_real_car(world, real["car"], real["motor_gain"])
        camera_xyz, imu_xyz = car_info["camera_xyz"], car_info["imu_xyz"]
        world.find("./model[@name='rover']/link[@name='base_link']/sensor[@name='imu']/pose").text = _fmt((*imu_xyz, 0, 0, 0))
        cam = real["car"]["camera"]
        camera_width, camera_height, camera_rate_hz = cam["width"], cam["height"], cam["rate_hz"]
        camera_hfov_rad, camera_pitch_deg = cam["horizontal_fov_rad"], cam["pitch_deg"]
    camera = _configure_camera(world, camera_width, camera_height, camera_rate_hz,
                               camera_hfov_rad, camera_pitch_deg, with_depth, depth_rate_hz, camera_xyz)
    if stereo_baseline_m > 0:
        _add_right_camera(world, stereo_baseline_m)
    if real:
        placed = real["layout"]["obstacles"]
        for item in placed:   # 小方塊每面 1 塊色塊（260 個方塊，色塊太多 Gazebo 渲染變慢）
            _add_box(world, rng, item, _random_color(rng), 1 if min(item["sx"], item["sy"]) < 0.3 else 2)
    else:
        placed = _place_obstacles(world, rng, obstacles, layout, (start_x, start_y))
    if not 0 < texture_density <= 1:
        raise ValueError("texture_density 需介於 0（不含）到 1")
    texture_count = (_add_texture(world, random.Random(seed ^ 0x7E57), texture_density, random.Random(seed ^ 0xD3), room_half)
                     if texture else 0)
    # spawn_xy_yaw（099）：只移動車子的出生位置，障礙物照 start_xy_yaw 擺（同一個場景），載入地圖包開機定位的測試用
    rx, ry, ryaw = spawn_xy_yaw if spawn_xy_yaw is not None else (start_x, start_y, start_yaw)
    world.find("./model[@name='rover']/pose").text = _fmt((rx, ry, 0.067, 0, 0, ryaw))
    marker_xy = (start_x + 0.8 * math.cos(start_yaw), start_y + 0.8 * math.sin(start_yaw))   # 出生點正前方 0.8 m
    if goal_marker:
        _add_goal_marker(world, marker_xy)

    output.parent.mkdir(parents=True, exist_ok=True)
    sdf_path, urdf_path, json_path = (output.with_suffix(s) for s in (".sdf", ".urdf", ".json"))
    ET.indent(tree, space="  ")
    tree.write(sdf_path, encoding="utf-8", xml_declaration=True)
    urdf = _robot_urdf(imu_xyz, camera_pitch_deg, stereo_baseline_m, camera_xyz)
    ET.indent(urdf, space="  ")
    urdf.write(urdf_path, encoding="utf-8", xml_declaration=True)

    r = LOOP_HALF_M
    route = real["layout"]["route"] if real else ([[-r, -r], [-r, r], [r, r], [r, -r], [-r, -r]] if layout == "loop" else None)
    manifest = {
        "seed": seed,
        "room_half_m": room_half,
        "layout": layout,
        "obstacles": placed,
        "texture_patches": texture_count,
        "texture_density": texture_density,
        "start_xy_yaw": [start_x, start_y, start_yaw],
        "spawn_xy_yaw": [rx, ry, ryaw],
        "loop_route_world": route,
        "camera": camera,
        "camera_xyz_in_base": list(camera_xyz),
        "imu": {"mount": imu_mount, "xyz_in_base": list(imu_xyz),
                "rate_hz": imu_rate_hz, **MPU6050_NOISE, **imu_discrete, "accel_scale": list(SIM_ACCEL_SCALE)},
        # 右相機的光學座標系 = 左相機光學座標系沿 x（朝右）平移 baseline_m
        "stereo": {"baseline_m": stereo_baseline_m, "right_topic": "/camera_right/image_raw"}
                  if stereo_baseline_m > 0 else None,
        "with_depth": with_depth,
        "depth_rate_hz": depth_rate_hz if with_depth else None,
        "files": {"sdf": str(sdf_path), "urdf": str(urdf_path)},
    }
    if goal_marker:
        manifest["goal_marker_xy"] = [round(v, 3) for v in marker_xy]
    if real:
        cells = int(round(2 * (room_half + 0.5) / 0.05))
        manifest["real"] = {"source": real["source"], "motor_gain": list(real["motor_gain"]), "center_in_real_map": real["layout"]["center"],
                            "lap_length_m": real["layout"]["lap_length_m"], "lap_duration_s": real["layout"]["lap_duration_s"],
                            "wheels": {"y": car_info["wheel_y"], "x": car_info["wheel_x"]}, "diff_drive": car_info["diff_drive"]}
        manifest["footprint"] = real["car"]["footprint"]
        manifest["map"] = {"origin_xy": [-(room_half + 0.5)] * 2, "size_xy": [cells, cells]}   # live_mapper 要裝得下房間
    json_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True, help="輸出路徑（副檔名會被取代）")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--obstacles", type=int, default=8)
    parser.add_argument("--layout", choices=("loop", "random"), default="loop",
                        help="loop：保留繞牆一圈的走廊給資料收集；random：障礙物可放在任何地方")
    parser.add_argument("--no-texture", action="store_true", help="素面牆與地板（對照組）")
    parser.add_argument("--texture-density", type=float, default=1.0,
                        help="紋理色塊保留比例（0–1，預設 1；0.2 約是素面房間加少量家具的程度，更新紀錄 059）")
    parser.add_argument("--imu-mount", choices=sorted(IMU_MOUNTS), default="chassis")
    parser.add_argument("--imu-rate", type=float, default=200.0)
    parser.add_argument("--camera-width", type=int, default=640)
    parser.add_argument("--camera-height", type=int, default=480)
    parser.add_argument("--camera-rate", type=float, default=20.0)
    parser.add_argument("--camera-hfov", type=float, default=1.2, help="水平視角（rad）")
    parser.add_argument("--camera-pitch-deg", type=float, default=0.0, help="正值為朝下")
    parser.add_argument("--no-depth", action="store_true", help="不產生真值深度相機")
    parser.add_argument("--depth-rate", type=float, default=5.0, help="真值深度相機頻率（Hz）；建圖不需要和 RGB 一樣快")
    parser.add_argument("--goal-marker", action="store_true", help="加一個可以在 Gazebo 畫面拖曳的目標標記（互動模式）")
    parser.add_argument("--stereo-baseline", type=float, default=0.0,
                        help="雙目基線（m），0 為單目；右相機發布 /camera_right/image（更新紀錄 056）")
    parser.add_argument("--spawn-xy-yaw", type=float, nargs=3, default=None,
                        help="車子出生位置與朝向（rad），障礙物照預設出生點擺（099 開機定位測試）")
    parser.add_argument("--real-run", type=Path, default=None,
                        help="實際場地（110）：實車的輸出資料夾（loop_closure.json、slam_base.tum、car/car.json）")
    parser.add_argument("--real-map", type=Path, default=None, help="實際場地：實車建圖圈後的 map.npz（地圖包）")
    parser.add_argument("--motor-gain", type=float, nargs=2, default=(1.2, 2.1),
                        help="實際場地：DiffDrive 的比例參數 直線 原地轉。實車實際 ÷ 指令：091 直線約 1.2、096 原地轉 1.46–1.80；"
                             "四輪原地轉會打滑，參數 1.6 時模擬量到 1.13（realsim1），所以原地轉參數用 2.1")
    parser.add_argument("--room-half", type=float, default=5.0, help="實際場地：房間半寬 m（要裝得下實車地圖）")
    args = parser.parse_args()
    real = None
    if args.real_run or args.real_map:
        if not (args.real_run and args.real_map):
            parser.error("--real-run 和 --real-map 要一起給")
        sys.path.insert(0, str(ROOT))
        from real_layout import load_real_layout
        lay = load_real_layout(args.real_map, args.real_run / "loop_closure.json", args.real_run / "slam_base.tum")
        if max(lay["half_extent"]) > args.room_half - 0.2:
            parser.error(f"實車地圖半寬 {max(lay['half_extent']):.2f} m，--room-half 要再大")
        real = {"layout": lay, "car": json.loads((args.real_run / "car" / "car.json").read_text(encoding="utf-8")),
                "motor_gain": tuple(args.motor_gain), "room_half": args.room_half,
                "source": {"run": str(args.real_run), "map": str(args.real_map)}}
    manifest = generate_world(
        args.output, seed=args.seed, obstacles=args.obstacles, layout=args.layout,
        texture=not args.no_texture, imu_mount=args.imu_mount, imu_rate_hz=args.imu_rate,
        camera_width=args.camera_width, camera_height=args.camera_height,
        camera_rate_hz=args.camera_rate, camera_hfov_rad=args.camera_hfov,
        camera_pitch_deg=args.camera_pitch_deg, with_depth=not args.no_depth, depth_rate_hz=args.depth_rate,
        goal_marker=args.goal_marker, stereo_baseline_m=args.stereo_baseline, texture_density=args.texture_density,
        spawn_xy_yaw=tuple(args.spawn_xy_yaw) if args.spawn_xy_yaw else None, real=real)
    print(f"已產生 {manifest['files']['sdf']}：{len(manifest['obstacles'])} 個障礙物、"
          f"{manifest['texture_patches']} 塊紋理（seed={args.seed}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
