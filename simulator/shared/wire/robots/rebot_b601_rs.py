"""reBot Arm B601-RS (ROS 2 Jazzy): the wire of Seeed's authoritative boot,
`ros2 launch rebotarm_bringup bringup.launch.py model:=rs channel:=can0`.

Real, unchanged, from the pinned Seeed-Projects/reBotArmController_ROS2 revision (built
into the image's workspace /opt/rsim_ws, the SDK reBotArm_control_py at its pinned
revision in the workspace's third_party/ where the controller looks for it): the launch
file itself, /reBotArmController (rebotarmcontroller with the SDK's grouped control loop,
Pinocchio kinematics and gravity) and the stock /robot_state_publisher it starts, with the
robot_description the launch generates from the vendor URDF. Simulated: the hardware below
the SDK -- the CAN bus and the seven RobStride motors -- as a drop-in `motorbridge`
(`sim_libs/motorbridge.py`) put first on the launch's PYTHONPATH, so the vendor's
`from motorbridge import Controller, Mode, CallError` drives the simulated arm.

The boot's two `sudo ip link set can0 ...` steps configure the host's SocketCAN interface;
the simulation has no CAN interface, so they are not run.

The wrist camera is the approved community camera boot of Seeed's grasping guide
(`ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true
depth_module.depth_profile:=640x360x30 depth_module.color_profile:=640x360x30`): the Intel
RealSense D405 as `/camera/camera` (`ros2_realsense.py`: the node's recorded streams,
parameters, services, action and static transforms, from the rendered model cameras on the
gripper), with the messages of realsense-ros at its recorded revision built into the
workspace as the guide builds the wrapper. No transform joins camera_link to the arm: the
camera boot publishes none (the record).
"""

from __future__ import annotations

from pathlib import Path

from robots import _plan

LIBS = Path(__file__).resolve().parent / "sim_libs"
BOOT = "ros2 launch rebotarm_bringup bringup.launch.py model:=rs channel:=can0"


def plan(robot, iface, describe):
    p = _plan.Plan()
    p.add("bringup", ["bash", "-c", f"PYTHONPATH={LIBS}:$PYTHONPATH exec {BOOT}"])
    p.add("/camera/camera", ["python3", "-u", str(_plan.WIRE / "ros2_realsense.py")])
    return p
