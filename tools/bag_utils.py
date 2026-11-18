"""讀取 rosbag2（MCAP）的共用函式。"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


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
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id="mcap"),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    reader.set_filter(rosbag2_py.StorageFilter(topics=[t for t in topics if t in types]))
    classes = {t: get_message(types[t]) for t in topics if t in types}
    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        yield topic, t_ns, deserialize_message(data, classes[topic])


def stamp_s(msg) -> float:
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def pose_to_tum(stamp: float, pose) -> str:
    p, q = pose.position, pose.orientation
    return f"{stamp:.9f} {p.x:.6f} {p.y:.6f} {p.z:.6f} {q.x:.9f} {q.y:.9f} {q.z:.9f} {q.w:.9f}"
