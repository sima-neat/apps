"""Start detector_node.py, then vlm_node.py. When one stops, the other is stopped too."""

from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, RegisterEventHandler, Shutdown
from launch.event_handlers import OnProcessIO
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

PYTHON_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = PYTHON_DIR.parent / "common" / "config.yaml"


def python_node(name: str) -> Node:
    return Node(
        executable="python3",
        arguments=[str(PYTHON_DIR / f"{name}.py"), "--config", LaunchConfiguration("config")],
        exec_name=name,
        output="screen",
        on_exit=Shutdown(reason=f"{name} stopped"),
        # Seconds after Ctrl-C before launch sends SIGTERM, and seconds from there to SIGKILL. The
        # defaults of 5 could kill a node that is still loading its model or writing a description.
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


def generate_launch_description() -> LaunchDescription:
    detector = python_node("detector_node")
    vlm = python_node("vlm_node")
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "config", default_value=str(DEFAULT_CONFIG), description="The config file."
            ),
            detector,
            # A VLM takes all the accelerator memory it finds, so the detector gets its part first.
            start_after(detector, "detector ready", vlm),
        ]
    )
