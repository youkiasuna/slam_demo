"""讀取 rosbag2（MCAP）的共用函式。"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

try:
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
except ImportError:   # pixi 的 depth 環境沒有 rosbag2_py：read_timed 改用純 Python 的 rosbags（更新紀錄 073）
    rosbag2_py = None


def bag_topics(bag: Path) -> set[str]:
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id="mcap"),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    return {t.name for t in reader.get_all_topics_and_types()}


def read_messages(bag: Path, topics: list[str]) -> Iterator[tuple[str, object]]:
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id="mcap"),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    missing = [t for t in topics if t not in types]
    if missing:
        raise ValueError(f"bag 裡沒有話題：{missing}")
    reader.set_filter(rosbag2_py.StorageFilter(topics=topics))
    classes = {t: get_message(types[t]) for t in topics}
    while reader.has_next():
        topic, data, _ = reader.read_next()
        yield topic, deserialize_message(data, classes[topic])


def read_timed(bag: Path, topics: list[str]) -> Iterator[tuple[str, int, object]]:
    """和 read_messages 一樣，另外給錄影收到的時間（ns，主機時鐘）：沒有 header 的訊息（/cmd_vel 的 Twist）用這個。"""
    if rosbag2_py is None:
        yield from _read_timed_rosbags(bag, topics)
        return
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id="mcap"),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    reader.set_filter(rosbag2_py.StorageFilter(topics=[t for t in topics if t in types]))
    classes = {t: get_message(types[t]) for t in topics if t in types}
    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        yield topic, t_ns, deserialize_message(data, classes[topic])


def _read_timed_rosbags(bag: Path, topics: list[str]) -> Iterator[tuple[str, int, object]]:
    """rosbags 版的 read_timed：訊息欄位名稱和 rclpy 的相同（Image.data 是 numpy 陣列）。"""
    from rosbags.rosbag2 import Reader
    from rosbags.typesys import Stores, get_typestore
    store = get_typestore(Stores.ROS2_JAZZY)
    with Reader(bag) as reader:
        conns = [c for c in reader.connections if c.topic in topics]
        for conn, t_ns, raw in reader.messages(connections=conns):
            yield conn.topic, t_ns, store.deserialize_cdr(raw, conn.msgtype)


def stamp_s(msg) -> float:
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def pose_to_tum(stamp: float, pose) -> str:
    p, q = pose.position, pose.orientation
    return f"{stamp:.9f} {p.x:.6f} {p.y:.6f} {p.z:.6f} {q.x:.9f} {q.y:.9f} {q.z:.9f} {q.w:.9f}"
