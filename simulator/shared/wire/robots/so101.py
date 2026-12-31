"""SO-101 (ROS 2 Jazzy): the approved community interface -- ros2_so_arm's
`controllers_bringup.launch.py` (hardware_type:=real) plus the usb_cam wrist camera.

Stock, unchanged: robot_state_publisher with the boot's robot_description, ros2_control's
ros2_control_node as /controller_manager with the recorded parameters, and the spawner
that loads and activates joint_state_broadcaster, joint_trajectory_controller and
gripper_controller (it exits once they are active, as on the robot; the wire is ready only
after it has exited with status 0, so the controllers' action servers accept goals). The
hardware plugin the boot names, feetech_ros2_driver/FeetechHardwareInterface, is the
simulator's stand-in of that name (docker/so101/feetech_ros2_driver, compiled into the
image), which talks to the simulated STS3215 bus (`so101_bus.py`) instead of a serial port.
Simulated: /usb_cam, the wrist camera (`ros2_usb_cam.py`).
"""

from __future__ import annotations

import common
from robots import _plan

CONTROLLERS = ("joint_state_broadcaster", "joint_trajectory_controller", "gripper_controller")


def params_file(robot, iface, *nodes) -> str:
    """A ROS 2 parameter file with the nodes' recorded parameters."""
    import yaml

    doc = {}
    for node in nodes:
        params = {}
        for row in common.params_of(iface, node):
            v = common.param_value(robot, row)
            if isinstance(v, list) and not v:
                continue  # an empty list is the node's own default; YAML cannot type it
            params[row["name"]] = v   # dotted names are flat keys in a ROS 2 parameter file
        doc[node] = {"ros__parameters": params}
    path = f"/tmp/{robot.id}_{nodes[0].strip('/').replace('/', '_')}.yaml"
    with open(path, "w") as fh:
        yaml.safe_dump(doc, fh)
    return path


def plan(robot, iface, describe):
    p = _plan.Plan()
    p.add("so101-bus", ["python3", "-u", _plan.WIRE / "robots" / "so101_bus.py"])
    p.add("/robot_state_publisher",
          ["ros2", "run", "robot_state_publisher", "robot_state_publisher", "--ros-args",
           "-r", "__node:=robot_state_publisher",
           "--params-file", params_file(robot, iface, "/robot_state_publisher")])
    p.add("/controller_manager",
          ["ros2", "run", "controller_manager", "ros2_control_node", "--ros-args",
           "-r", "__node:=controller_manager", "-r", "~/robot_description:=/robot_description",
           "--params-file", params_file(robot, iface, "/controller_manager",
                                        *(f"/{c}" for c in CONTROLLERS))])
    dds = _plan.WIRE / "robots" / "so101_usb_cam_dds.xml"
    p.add("/usb_cam", ["env", f"FASTRTPS_DEFAULT_PROFILES_FILE={dds}", "python3", "-u", _plan.WIRE / "ros2_usb_cam.py"])
    p.add_oneshot("spawner", ["ros2", "run", "controller_manager", "spawner", *CONTROLLERS,
                              "--controller-manager", "/controller_manager"])
    return p
