"""AiNex (ROS 1 Noetic): the wire of `ainex_bringup/bringup.launch`.

Real, unchanged, from the pinned Hiwonder/ainex revision (built into the image at the
boot's own path /home/ubuntu/ros_ws): /ros_robot_controller (against the simulated board,
`sim_libs/ainex_board.py`, injected by `run_with_fakes.py`); /ainex_controller, the
vendor's gait engine and controller (walking_module.so, kinematics.so), walking with the
boot's own walking parameters, playing action groups, moving the head; /app (app_node.py
with its state machine: /app/enter's modes, /app/set_running, the colour picker, the
heartbeat, its GaitManager and MotionManager); the detectors start.launch runs,
/color_detection (color_detection_node.py) and /face_detect (face_detect_node.py, with
mediapipe 0.10.9 pinned by hash, docker/ainex/mediapipe.txt, on its path only); and
joystick_control.launch's /joystick_control (joystick_control.py, mapping /joy to walking
through its GaitManager, against the board's outputs alone, `sim_libs/ainex_board_outputs.py`,
for the buzzer it sounds). Stock: imu_calib (the vendor's copy), imu_complementary_filter,
the camera's nodelet manager with image_proc/rectify, web_video_server. Simulated: /camera
(the USB head camera), /joystick (an idle gamepad receiver), and /sensor (the user button),
a node that needs the robot's own peripherals, with its recorded endpoints and behaviour.

/app reads the environment variable `speaker_language`, which the robot's image sets and no
pinned source gives; it only picks the voice prompts the app plays (ainex_sdk voice_play.py:
the Chinese ones for `Chinese`, the english ones for any other value), and the container
has no audio, so the wire sets it to `English`.

Wire adaptations (the simulator's, not robot data; the record holds what the vendor nodes
do):

* /color_detection reads its LAB thresholds by colour name from the robot image's
  /home/ubuntu/software/lab_tool/lab_config.yaml at start and on update_lab, a file in no
  pinned source. The wire writes one holding no colour name (`lab: {Mono: {}}`, the
  structure the node reads), so a colour asked for by name (use_name true, as /app's
  color_detect mode asks for red, green and blue) is never found, while a colour given by
  explicit LAB thresholds (use_name false, as /app's colour picker sends) is detected as on
  the robot.
* Action groups: no .d6a file is in any pinned source, so the vendor's own groups cannot be
  played. The simulator writes the record's estimated groups (`ainex_actions.py`,
  robots_specs/ainex/action_groups.yml) where the vendor player reads them: `wave`,
  `raise_hands`, `nod`, and a stand-in under every vendor name the pinned code plays
  (left_shot, greet, stand, ...) -- ESTIMATES, not vendor data. They
  play through the vendor path unchanged (/app/set_action -> ainex_controller ->
  MotionManager.run_action -> bus servos); any other name answers as the controller answers
  an unknown name.
"""

from __future__ import annotations

import shlex
from pathlib import Path

import common
from robots import _plan
from robots._ros1_drivers import UsbCam

HERE = Path(__file__).resolve().parent
WS = Path("/home/ubuntu/ros_ws")
KIN = WS / "src/ainex_driver/ainex_kinematics"
ACTIONS = Path("/home/ubuntu/software/ainex_controller/ActionGroups")
#: color_detection_node.py's LAB_CONFIG_PATH, and what the wire writes there (the module
#: docstring): the structure the node reads (lab_config['lab']['Mono']), no colour name in it
LAB_CONFIG = Path("/home/ubuntu/software/lab_tool/lab_config.yaml")
LAB_CONFIG_TEXT = "lab:\n  Mono: {}\n"
#: where the image installs /face_detect's pinned mediapipe (docker/ainex/mediapipe.txt)
MEDIAPIPE = "/opt/mediapipe"
EXAMPLES = "$(rospack find ainex_example)/scripts"


def plan(robot, iface, describe):
    import yaml

    p = _plan.Plan()
    p.overlays.append(str(WS / "devel/setup.bash"))
    ctl = KIN / "config/servo_controller.yaml"
    if ctl.is_file():
        p.params["/ainex_controller/controllers"] = yaml.safe_load(ctl.read_text())["controllers"]
    # the record's estimated action groups, as .d6a files where the vendor player reads them
    # (offsets from the recorded init pose, the init_pose parameter served from ros.yml)
    p.prepare.append(f"python3 {HERE / 'ainex_actions.py'} {ctl} {ACTIONS}")
    fakes = HERE / "sim_libs" / "run_with_fakes.py"
    p.add("/ros_robot_controller", ["bash", "-c",
          f"exec python3 {fakes} ros_robot_controller.ros_robot_controller_sdk=ainex_board -- "
          "$(rospack find ros_robot_controller)/scripts/ros_robot_controller_node.py "
          "__name:=ros_robot_controller"])
    p.add("/ainex_controller", ["bash", "-c",
          "exec python3 $(rospack find ainex_kinematics)/scripts/ainex_controller.py "
          "__name:=ainex_controller"])
    p.add("/imu_calib", ["rosrun", "imu_calib", "apply_calib", "__name:=imu_calib",
                         "raw:=/ros_robot_controller/imu_raw", "corrected:=imu_corrected"])
    p.add("/imu_filter", ["rosrun", "imu_complementary_filter", "complementary_filter_node",
                          "__name:=imu_filter", "imu/data_raw:=imu_corrected", "imu/data:=imu",
                          "imu/mag:=/ros_robot_controller/mag"])
    p.add("/camera/manager", ["rosrun", "nodelet", "nodelet", "manager", "--no-bond",
                              "__name:=manager", "__ns:=/camera"])
    p.add("/camera/rectify_color", ["rosrun", "nodelet", "nodelet", "load", "image_proc/rectify",
                                    "manager", "--no-bond", "__name:=rectify_color",
                                    "__ns:=/camera", "camera:=camera",
                                    "image_mono:=/camera/image_raw",
                                    "camera_info:=/camera/camera_info",
                                    "image_rect:=/camera/image_rect_color"])
    p.add("/web_video_server", ["rosrun", "web_video_server", "web_video_server",
                                "__name:=web_video_server"])
    for node in ("/camera", "/joystick", "/sensor"):
        _plan.ros1_emulated(p, node)
    # joystick_control.launch's gamepad mapper, unchanged: the Board it opens for its buzzer is
    # the board's outputs alone (the board node holds the servos), its GaitManager the gait
    # engine's own topics and services
    p.add("/joystick_control", ["bash", "-c",
          f"exec python3 {fakes} ros_robot_controller.ros_robot_controller_sdk="
          "ainex_board_outputs -- $(rospack find ainex_peripherals)/scripts/joystick_control.py "
          "__name:=joystick_control"])
    # start.launch's detectors, unchanged: the colour detector over a lab_config holding no
    # colour name, the face detector with the pinned mediapipe on its path
    p.prepare.append(f"mkdir -p {LAB_CONFIG.parent} && printf '%s' {shlex.quote(LAB_CONFIG_TEXT)}"
                     f" > {LAB_CONFIG}")
    p.add("/color_detection", ["bash", "-c", f"exec python3 {EXAMPLES}/color_detection/"
                               "color_detection_node.py __name:=color_detection"])
    p.add("/face_detect", ["bash", "-c", f"export PYTHONPATH={MEDIAPIPE}:$PYTHONPATH; exec python3 "
                           f"{EXAMPLES}/face_detect/face_detect_node.py __name:=face_detect"])
    # start.launch's app node, after the nodes whose services it waits for
    p.add("/app", ["bash", "-c", "export speaker_language=English; "
                   "exec python3 $(rospack find ainex_app)/scripts/app_node.py __name:=app"])
    return p


class HeadCamera(UsbCam):
    image_topic = "/camera/image_raw"


class Gamepad:
    """/joystick (joy_node with the gamepad receiver plugged in, the controller idle):
    /joy at autorepeat_rate 20 Hz with the neutral state, diagnostics at 1 Hz."""

    publishes = ("/joy", "/diagnostics")

    def __init__(self, node):
        self.node = node

    def start(self):
        import rospy
        from diagnostic_msgs.msg import DiagnosticStatus, KeyValue

        def joy(_):
            m = self.node.new("/joy")
            m.axes = [0.0] * 8
            m.buttons = [0] * 15
            self.node.publish("/joy", m)

        def diag(_):
            m = self.node.new("/diagnostics")
            st = DiagnosticStatus(level=0, name="joystick: Joystick Driver Status",
                                  message="OK", hardware_id="none")
            st.values = [KeyValue("topic", "/joy"), KeyValue("device", "/dev/input/js0"),
                         KeyValue("autorepeat rate (Hz)", "20.0")]
            m.status = [st]
            self.node.publish("/diagnostics", m)

        self._t1 = rospy.Timer(rospy.Duration(1.0 / 20.0), joy)
        self._t2 = rospy.Timer(rospy.Duration(1.0), diag)


class Sensor:
    """/sensor (sensor_node.py): /sensor/button/get_button_state every cycle of its loop
    while the button is enabled (it is at start), the button released -- the pin reads 1
    through its pull-up (ainex_sdk/button.py), so True; /sensor/button/enable switches it
    and answers (True, 'set_button_enable') as the node does."""

    TOPIC = "/sensor/button/get_button_state"
    publishes = (TOPIC,)

    def __init__(self, node):
        self.node = node
        self.enabled = True

    def start(self):
        import rospy

        def fire(_):
            if self.enabled:
                m = self.node.new(self.TOPIC)
                m.data = True
                self.node.publish(self.TOPIC, m)

        rate = common.rate_of(self.node.rows[self.TOPIC])
        self._timer = rospy.Timer(rospy.Duration(1.0 / rate), fire)

    def on_service(self, name, req):
        if name == "/sensor/button/enable":
            from std_srvs.srv import SetBoolResponse

            self.enabled = bool(req.data)
            return SetBoolResponse(success=True, message="set_button_enable")
        return None


BEHAVIOURS = {"/camera": HeadCamera, "/joystick": Gamepad, "/sensor": Sensor}
