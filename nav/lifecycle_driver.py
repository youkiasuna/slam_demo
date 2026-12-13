#!/usr/bin/env python3
"""依序把 Nav2 節點切到 active，取代 nav2 lifecycle_manager（118）。

lifecycle_manager 對每個節點只送一次 change_state、無限期等回應；服務剛探索到時請求偶爾遺失
（節點沒印出 Configuring），整個 Nav2 就卡住，重啟也常再卡。這裡每一步都有逾時：
逾時就查節點目前狀態，已經到了就繼續，沒到就換新的服務客戶端重送。
bond_timeout 本來就是 0（不監看節點），所以不需要 bond。

用法：python nav/lifecycle_driver.py controller_server planner_server ...
"""
import sys
import time

import rclpy
from lifecycle_msgs.msg import State, Transition
from lifecycle_msgs.srv import ChangeState, GetState
from rclpy.node import Node

STEPS = [(Transition.TRANSITION_CONFIGURE, State.PRIMARY_STATE_INACTIVE, "configure"),
         (Transition.TRANSITION_ACTIVATE, State.PRIMARY_STATE_ACTIVE, "activate")]


def call(node, client, request, timeout):
    """送請求，逾時回 None（未完成的請求留給 rclpy 丟掉）。"""
    if not client.wait_for_service(timeout_sec=timeout):
        return None
    future = client.call_async(request)
    rclpy.spin_until_future_complete(node, future, timeout_sec=timeout)
    if not future.done():
        client.remove_pending_request(future)
        return None
    return future.result()


def get_state(node, name, timeout):
    client = node.create_client(GetState, f"/{name}/get_state")
    try:
        res = call(node, client, GetState.Request(), timeout)
        return None if res is None else res.current_state.id
    finally:
        node.destroy_client(client)


def drive(node, name, step, call_timeout, max_tries):
    """把一個節點做一步切換（configure 或 activate）。"""
    log = node.get_logger()
    transition, target, label = step
    for attempt in range(1, max_tries + 1):
        state = get_state(node, name, call_timeout)
        if state == target or (target == State.PRIMARY_STATE_INACTIVE and state == State.PRIMARY_STATE_ACTIVE):
            return True  # 上一次的回應遺失但切換其實做了
        client = node.create_client(ChangeState, f"/{name}/change_state")
        req = ChangeState.Request()
        req.transition.id = transition
        t0 = time.monotonic()
        res = call(node, client, req, call_timeout)
        node.destroy_client(client)
        if res is not None and res.success:
            log.info(f"{name} {label} OK（{time.monotonic() - t0:.1f} s）")
            return True
        why = "逾時" if res is None else "節點回報失敗"
        log.warn(f"{name} {label} 第 {attempt} 次{why}，查狀態後重送")
    log.error(f"{name} {label} 試了 {max_tries} 次仍未成功")
    return False


def main():
    rclpy.init(args=sys.argv)
    args = rclpy.utilities.remove_ros_args(sys.argv)[1:]
    node = Node("nav_lifecycle_driver")
    call_timeout = node.declare_parameter("call_timeout", 10.0).value
    max_tries = node.declare_parameter("max_tries", 5).value
    # 跟 lifecycle_manager 一樣：先全部 configure，再全部 activate
    ok = all(drive(node, name, step, call_timeout, max_tries) for step in STEPS for name in args)
    node.get_logger().info("Nav2 節點全部 active" if ok else "Nav2 啟動未完成")
    node.destroy_node()
    rclpy.shutdown()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
