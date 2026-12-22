"""Start the three model nodes, and the camera node unless image_topic names your camera's topic.

When one node stops, the others are stopped too.
"""

from pathlib import Path

from launch import LaunchContext, LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    OpaqueFunction,
    RegisterEventHandler,
    Shutdown,
)
from launch.event_handlers import OnProcessIO
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

PYTHON_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = PYTHON_DIR.parent / "common" / "config.yaml"


def python_node(name: str, remappings: list[tuple[str, str]]) -> Node:
    return Node(
        executable="python3",
        arguments=[str(PYTHON_DIR / f"{name}.py"), "--config", LaunchConfiguration("config")],
        remappings=remappings,
        exec_name=name,
        output="screen",
        on_exit=Shutdown(reason=f"{name} stopped"),
        # Seconds after Ctrl-C before launch sends SIGTERM, and then SIGKILL. A model load or an
        # answer finishes first, because killing it would leave the accelerator in use.
        sigterm_timeout="30",
        sigkill_timeout="10",
    )


def start_after(node: Node, ready: str, following: Node) -> RegisterEventHandler:
    """Start the following node once this node has printed that it is ready."""
    return RegisterEventHandler(
        OnProcessIO(
            target_action=node,
            on_stdout=lambda event: following if ready in event.text.decode() else None,
        )
    )


def nodes(context: LaunchContext) -> list[Node | RegisterEventHandler]:
    image_topic = LaunchConfiguration("image_topic").perform(context)
    remappings = [("image", image_topic)] if image_topic else []
    yolo = python_node("yolo_node", remappings)
    depth = python_node("depth_node", remappings)
    vlm = python_node("vlm_node", remappings)
    # A VLM takes all the accelerator memory it finds, so the other models get their part first.
    actions = [yolo, start_after(yolo, "yolo ready", depth), start_after(depth, "depth ready", vlm)]
    if not image_topic:
        actions.append(python_node("camera_node", remappings))
    return actions


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "config", default_value=str(DEFAULT_CONFIG), description="The config file."
            ),
            DeclareLaunchArgument(
                "image_topic",
                default_value="",
                description="Your camera's image topic, bgr8 or rgb8. Empty starts camera_node.",
            ),
            OpaqueFunction(function=nodes),
        ]
    )
