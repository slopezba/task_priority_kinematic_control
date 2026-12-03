from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnShutdown
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def _normalize_empty_gripper_lists(config):
    changed = False
    for key, value in config.items():
        if not isinstance(value, dict):
            continue
        if key == "ros__parameters":
            # Humble needs a nonempty sequence to infer the string-array type.
            if value.get("gripper_mesh_resources") == []:
                value["gripper_mesh_resources"] = [""]
                changed = True
            if value.get("gripper_mesh_offsets") == []:
                del value["gripper_mesh_offsets"]
                changed = True
        elif _normalize_empty_gripper_lists(value):
            changed = True
    return changed


def _launch_node(context):
    overrides = {
        "world_frame": LaunchConfiguration("world_frame"),
        "interactive_marker_namespace": LaunchConfiguration("interactive_marker_namespace"),
        "interactive_marker_suffix": LaunchConfiguration("interactive_marker_suffix"),
    }
    if "task_topic_prefix" in context.launch_configurations:
        overrides["task_topic_prefix"] = LaunchConfiguration("task_topic_prefix")
    actions = []
    config_file = Path(LaunchConfiguration("config_file").perform(context))
    config = yaml.safe_load(config_file.read_text()) if config_file.is_file() else None
    if isinstance(config, dict) and _normalize_empty_gripper_lists(config):
        with NamedTemporaryFile(
            mode="w", prefix="target_markers_", suffix=".yaml", delete=False
        ) as stream:
            yaml.safe_dump(config, stream)
            config_file = Path(stream.name)

        def cleanup_config(_context):
            config_file.unlink(missing_ok=True)

        actions.append(RegisterEventHandler(OnShutdown(on_shutdown=[
            OpaqueFunction(function=cleanup_config),
        ])))
    actions.append(
        Node(
            package="task_priority_kinematic_control",
            executable="task_priority_target_markers",
            name="task_priority_target_markers",
            output="screen",
            parameters=[config_file, overrides],
        )
    )
    return actions


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "config_file",
                default_value=PathJoinSubstitution(
                    [
                        FindPackageShare("task_priority_kinematic_control"),
                        "config",
                        "task_priority_target_markers.yaml",
                    ]
                ),
            ),
            DeclareLaunchArgument("world_frame", default_value="world_ned"),
            DeclareLaunchArgument(
                "interactive_marker_namespace",
                default_value="",
            ),
            DeclareLaunchArgument("interactive_marker_suffix", default_value="interactive_marker"),
            # An explicitly supplied launch prefix overrides YAML. Otherwise the node uses
            # the YAML prefix, falling back to the same CIRTESUB default as this argument.
            OpaqueFunction(function=_launch_node),
            DeclareLaunchArgument(
                "task_topic_prefix",
                default_value="/cirtesub/alpha/controller/task_priority/tasks",
            ),
        ]
    )
