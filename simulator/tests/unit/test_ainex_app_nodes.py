"""The AiNex's app-stack nodes on the wire (ros1_node.py with wire/robots/ainex.py), without
ROS: each presents the endpoints the record gives it, internal publishers and subscribers
included, and answers as the vendor node does (simulator spec §3 Real-robot fidelity,
Discovery answers)."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

SHARED = Path(__file__).resolve().parents[3] / "simulator" / "shared"
for p in (str(SHARED), str(SHARED / "wire")):
    if p not in sys.path:
        sys.path.insert(0, p)


class Msg:
    _slots = ()

    def __init__(self, *a, **kw):
        self.header = types.SimpleNamespace(stamp=None, frame_id="")
        self.data = None
        self.__dict__.update(kw)


class FakeRospy(types.ModuleType):
    def __init__(self, name="rospy"):
        super().__init__(name)
        self.pubs, self.subs, self.services, self.timers, self.proxies = {}, {}, {}, [], []
        self.params = {"/camera": {"camera_name": "camera", "image_topic": "image_raw"}}
        self.node_name = None
        test = self

        class Publisher:
            def __init__(self, topic, cls, queue_size=10, latch=False):
                self.topic, self.sent = topic, []
                self.connections, self.listeners = 0, []
                self.impl = types.SimpleNamespace(add_subscriber_listener=self.listeners.append)
                test.pubs.setdefault(topic, []).append(self)

            def get_num_connections(self):
                return self.connections

            def publish(self, msg):
                self.sent.append(msg)

        class Subscriber:
            def __init__(self, topic, cls, cb, callback_args=None, queue_size=None):
                self.topic, self.cb, self.args, self.alive = topic, cb, callback_args, True
                test.subs.setdefault(topic, []).append(self)

            def unregister(self):
                self.alive = False

        class Service:
            def __init__(self, name, cls, handler):
                test.services[name] = handler

        class Timer:
            def __init__(self, period, cb):
                test.timers.append((period, cb))

        class Duration:
            def __init__(self, s):
                self.s = s

        class ServiceProxy:
            def __init__(self, name, cls):
                self.name = name

            def __call__(self, *a):
                test.proxies.append((self.name, a))

        self.Publisher, self.Subscriber, self.Service = Publisher, Subscriber, Service
        self.Timer, self.Duration, self.ServiceProxy = Timer, Duration, ServiceProxy
        self.Time = types.SimpleNamespace(from_sec=lambda t: t)
        self.ServiceException = type("ServiceException", (Exception,), {})

    def init_node(self, name, **kw):
        self.node_name = "/" + name

    def get_name(self):
        return self.node_name

    def logerr(self, msg, *args):
        self.errors = getattr(self, "errors", []) + [msg % args if args else msg]

    @staticmethod
    def is_shutdown():
        return True      # behaviours' own loops end at once; tests drive them by hand

    def get_param(self, name, default=None):
        return self.params.get(name, default)


@pytest.fixture
def make_node(monkeypatch):
    rospy = FakeRospy()
    monkeypatch.setitem(sys.modules, "rospy", rospy)
    srv_cls = type("Srv", (), {"_response_class": Msg})
    roslib = types.ModuleType("roslib")
    roslib.message = types.SimpleNamespace(get_message_class=lambda t: Msg,
                                           get_service_class=lambda t: srv_cls)
    monkeypatch.setitem(sys.modules, "roslib", roslib)
    monkeypatch.setitem(sys.modules, "roslib.message", roslib.message)
    for mod, attrs in {"std_srvs": {}, "std_srvs.srv": {"SetBoolResponse": Msg,
                                                        "EmptyResponse": Msg},
                       "sensor_msgs": {}, "sensor_msgs.msg": {"Image": Msg},
                       "ainex_interfaces": {},
                       "ainex_interfaces.srv": {"SetWalkingCommand": object}}.items():
        m = types.ModuleType(mod)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, mod, m)
    monkeypatch.setenv("RSIM_ROBOT", "ainex")
    monkeypatch.delitem(sys.modules, "ros1_node", raising=False)
    import ros1_node

    def make(name):
        node = ros1_node.Node(name)
        return node, rospy
    return make


def test_the_app_is_the_vendors_node(monkeypatch):
    """/app is start.launch's app_node.py itself, run unchanged with the environment it reads
    (speaker_language), started after the nodes whose services it waits for; the wire
    simulates no /app behaviour of its own."""
    monkeypatch.setenv("RSIM_ROBOT", "ainex")
    import common
    import registry
    from robots import ainex

    plan = ainex.plan(registry.get("ainex"), common.interface(registry.get("ainex")), {})
    labels = [label for label, _ in plan.procs]
    cmd = dict(plan.procs)["/app"]
    assert cmd[:2] == ["bash", "-c"]
    assert "export speaker_language=English;" in cmd[2]
    assert "$(rospack find ainex_app)/scripts/app_node.py __name:=app" in cmd[2]
    assert labels.index("/app") > max(labels.index(n) for n in ("/sensor", "/ainex_controller",
                                                                "/ros_robot_controller"))
    assert "/app" not in ainex.BEHAVIOURS
    assert not any("ros1_node.py" in " ".join(c) and c[-1] == "/app" for c in dict(plan.procs).values())


def test_sensor_button_stream_follows_enable(make_node):
    node, rospy = make_node("/sensor")
    [(period, fire)] = rospy.timers
    assert abs(period.s - 1 / 50) < 1e-9
    [pub] = rospy.pubs["/sensor/button/get_button_state"]
    fire(None)
    assert len(pub.sent) == 1 and pub.sent[0].data is True     # released (pull-up)
    res = rospy.services["/sensor/button/enable"](Msg(data=False))
    assert res.success is True and res.message == "set_button_enable"
    fire(None)
    assert len(pub.sent) == 1
    rospy.services["/sensor/button/enable"](Msg(data=True))
    fire(None)
    assert len(pub.sent) == 2


def test_the_detectors_are_the_vendors_nodes(monkeypatch):
    """/color_detection and /face_detect are start.launch's color_detection_node.py and
    face_detect_node.py, run unchanged; the wire simulates no detector behaviour of its
    own. The colour detector's lab_config.yaml (in no pinned source) is written before the
    graph starts with the structure the node reads -- lab_config['lab']['Mono'] -- and no
    colour name in it; the face detector runs with the image's pinned mediapipe on its path."""
    import subprocess

    import yaml

    monkeypatch.setenv("RSIM_ROBOT", "ainex")
    import common
    import registry
    from robots import ainex

    plan = ainex.plan(registry.get("ainex"), common.interface(registry.get("ainex")), {})
    procs = dict(plan.procs)
    for node, script in (("/color_detection", "color_detection/color_detection_node.py"),
                         ("/face_detect", "face_detect/face_detect_node.py")):
        assert node not in ainex.BEHAVIOURS
        cmd = procs[node]
        assert cmd[:2] == ["bash", "-c"] and "ros1_node.py" not in cmd[2]
        assert f"exec python3 $(rospack find ainex_example)/scripts/{script} " \
               f"__name:={node[1:]}" in cmd[2]
    assert f"export PYTHONPATH={ainex.MEDIAPIPE}:$PYTHONPATH;" in procs["/face_detect"][2]
    assert "PYTHONPATH" not in procs["/color_detection"][2]
    [write] = [s for s in plan.prepare if str(ainex.LAB_CONFIG) in s]
    out = subprocess.run(["bash", "-c", write.replace(str(ainex.LAB_CONFIG), "/dev/stdout")
                          .replace(f"mkdir -p {ainex.LAB_CONFIG.parent} && ", "")],
                         capture_output=True, text=True, check=True).stdout
    assert yaml.safe_load(out) == {"lab": {"Mono": {}}}


def test_joystick_control_is_the_vendors_node(monkeypatch):
    """/joystick_control is joystick_control.launch's joystick_control.py itself, run unchanged
    under its recorded name, its Board the board's outputs alone (it opens the board only for
    the start button's buzzer), after the gait engine its GaitManager drives; the wire
    simulates no /joystick_control behaviour of its own."""
    monkeypatch.setenv("RSIM_ROBOT", "ainex")
    import common
    import registry
    from robots import ainex

    plan = ainex.plan(registry.get("ainex"), common.interface(registry.get("ainex")), {})
    labels = [label for label, _ in plan.procs]
    cmd = dict(plan.procs)["/joystick_control"]
    assert cmd[:2] == ["bash", "-c"] and "ros1_node.py" not in cmd[2]
    assert cmd[2].startswith(f"exec python3 {ainex.HERE / 'sim_libs' / 'run_with_fakes.py'} "
                             "ros_robot_controller.ros_robot_controller_sdk=ainex_board_outputs "
                             "-- $(rospack find ainex_peripherals)/scripts/joystick_control.py "
                             "__name:=joystick_control")
    assert labels.index("/joystick_control") > labels.index("/ainex_controller")
    assert "/joystick_control" not in ainex.BEHAVIOURS


def test_the_board_joystick_control_opens_needs_no_simulation(monkeypatch):
    """The Board joystick_control.py opens takes its buzzer command (start, #L131) and does
    nothing, as the board node's simulated board does; it opens no link to the simulation and
    has no servo, IMU or button of its own -- those are the board node's."""
    import common

    def no_link(*a, **k):
        raise AssertionError("the outputs board opened a link to the simulation")

    monkeypatch.setattr(common, "SimLink", no_link)
    monkeypatch.delitem(sys.modules, "ainex_board_outputs", raising=False)
    sys.path.insert(0, str(SHARED / "wire" / "robots" / "sim_libs"))
    try:
        import ainex_board
        import ainex_board_outputs
    finally:
        sys.path.remove(str(SHARED / "wire" / "robots" / "sim_libs"))
    board = ainex_board_outputs.Board()
    assert board.set_buzzer(1900, 0.1, 0.05, 1) is None
    assert ainex_board_outputs.Board is ainex_board.Outputs
    assert issubclass(ainex_board.Board, ainex_board.Outputs)
    assert not any(hasattr(board, m) for m in ("bus_servo_set_position", "get_imu",
                                               "get_button", "enable_reception"))
