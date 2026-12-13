"""精簡版 Nav2：只啟動控制、規劃、恢復行為、BT 導航與生命週期管理。

用法：ros2 launch nav/launch/nav.launch.py params_file:=nav/config/nav2_params.yaml [use_sim_time:=false]
（實車用 use_sim_time:=false，參數檔裡的 use_sim_time 也要改，scripts/run_real.sh 會處理）
控制器輸出 /cmd_vel_nav，經 collision monitor（即時深度點雲緊急煞車）後才到 /cmd_vel。
"""

import os
import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, TimerAction
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

NODES = [
    ("nav2_controller", "controller_server", [("cmd_vel", "/cmd_vel_nav")]),
    ("nav2_planner", "planner_server", []),
    ("nav2_behaviors", "behavior_server", [("cmd_vel", "/cmd_vel_nav")]),
    ("nav2_bt_navigator", "bt_navigator", []),
    ("nav2_collision_monitor", "collision_monitor", []),
]


def generate_launch_description() -> LaunchDescription:
    params = LaunchConfiguration("params_file")
    actions = [DeclareLaunchArgument("params_file", description="Nav2 參數檔"),
               DeclareLaunchArgument("use_sim_time", default_value="true", description="模擬 true、實車 false"),
               DeclareLaunchArgument("manager_delay", default_value="5.0", description="生命週期管理晚幾秒（牆鐘）才開始"),
               DeclareLaunchArgument("lifecycle_driver", default_value="true",
                                     description="true：nav/lifecycle_driver.py（每步逾時重送，118）；false：nav2 lifecycle_manager")]
    use_driver = LaunchConfiguration("lifecycle_driver")
    names = [name for _, name, _ in NODES]
    driver = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "lifecycle_driver.py")
    sim_time = ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool)
    for package, executable, remaps in NODES:
        actions.append(Node(package=package, executable=executable, name=executable, output="screen",
                            parameters=[params], remappings=remaps))
    actions.append(TimerAction(period=LaunchConfiguration("manager_delay"), actions=[
        Node(package="nav2_lifecycle_manager", executable="lifecycle_manager", name="lifecycle_manager_navigation",
             output="screen", condition=UnlessCondition(use_driver),
             parameters=[{"use_sim_time": sim_time, "autostart": True, "bond_timeout": 0.0, "node_names": names}]),
        ExecuteProcess(cmd=[sys.executable, driver, *names], output="screen", name="lifecycle_driver",
                       condition=IfCondition(use_driver))]))
    return LaunchDescription(actions)
