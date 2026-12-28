"""Bring up the cameras and selected teleoperation source on the Ubuntu USB host."""

import os
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import AndSubstitution, EqualsSubstitution, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    defaults = {
        "project_dir": os.getcwd(),
        "port": "/dev/ttyACM0",
        "robot_id": "my_follower",
        "wrist_device": "auto",
        "top_device": "auto",
        "cameras": "true",
        "camera_fps": "30.0",
        "xbox": "true",
        "controller_index": "0",
        "enable_motion": "false",
        "policy_mode": "off",
        "teleop_source": "xbox",
        "preview_joint": "shoulder_pan",
        "relative_wrist_recovery": "false",
        "relative_fixed_start": "false",
        "relative_passive_wrist": "false",
        "relative_defer_wrist": "false",
        "relative_reverse_joints": "",
        "relative_test_joint": "",
        "relative_trace": "false",
        "follower": "true",
    }
    arguments = [DeclareLaunchArgument(key, default_value=value) for key, value in defaults.items()]
    project = {"project_dir": LaunchConfiguration("project_dir")}
    nodes = [
        Node(
            package="so101_bringup", executable="camera", namespace="so101",
            output="screen", condition=IfCondition(LaunchConfiguration("cameras")),
            additional_env={
                "FASTRTPS_DEFAULT_PROFILES_FILE": os.environ.get(
                    "FASTRTPS_DEFAULT_PROFILES_FILE",
                    str(Path(__file__).with_name("camera_transport.xml")),
                )
            },
            parameters=[
                {f"{view}_device": LaunchConfiguration(f"{view}_device") for view in ("wrist", "top")},
                {"fps": ParameterValue(LaunchConfiguration("camera_fps"), value_type=float)},
            ],
        ),
        Node(
            package="so101_bringup", executable="xbox_input", namespace="so101",
            output="screen", condition=IfCondition(AndSubstitution(
                LaunchConfiguration("xbox"), EqualsSubstitution(LaunchConfiguration("teleop_source"), "xbox")
            )),
            parameters=[project, {"controller_index": ParameterValue(
                LaunchConfiguration("controller_index"), value_type=int
            )}],
        ),
        Node(
            package="so101_bringup", executable="follower", namespace="so101",
            output="screen", condition=IfCondition(LaunchConfiguration("follower")),
            parameters=[project, {
                "port": LaunchConfiguration("port"), "robot_id": LaunchConfiguration("robot_id"),
                "policy_mode": ParameterValue(LaunchConfiguration("policy_mode"), value_type=str),
                "teleop_source": ParameterValue(LaunchConfiguration("teleop_source"), value_type=str),
                "preview_joint": ParameterValue(LaunchConfiguration("preview_joint"), value_type=str),
                "relative_wrist_recovery": ParameterValue(
                    LaunchConfiguration("relative_wrist_recovery"), value_type=bool
                ),
                "relative_fixed_start": ParameterValue(
                    LaunchConfiguration("relative_fixed_start"), value_type=bool
                ),
                "relative_passive_wrist": ParameterValue(
                    LaunchConfiguration("relative_passive_wrist"), value_type=bool
                ),
                "relative_defer_wrist": ParameterValue(
                    LaunchConfiguration("relative_defer_wrist"), value_type=bool
                ),
                "relative_reverse_joints": ParameterValue(
                    LaunchConfiguration("relative_reverse_joints"), value_type=str
                ),
                "relative_test_joint": ParameterValue(
                    LaunchConfiguration("relative_test_joint"), value_type=str
                ),
                "relative_trace": ParameterValue(
                    LaunchConfiguration("relative_trace"), value_type=bool
                ),
                "enable_motion": ParameterValue(LaunchConfiguration("enable_motion"), value_type=bool),
            }],
        ),
    ]
    return LaunchDescription(arguments + nodes)
