"""A simulated ROS 1 node's transform topics (ros1_node.py, without ROS): a node the record
lists among a transform topic's publishers but gives no transform of its own (its `tf` rows)
advertises the topic and never sends on it -- the myAGV's odometry node on /tf (a
tf::TransformBroadcaster member whose one sendTransform is commented out), the ROSMASTER's
Astra driver on /tf_static (a StaticTransformBroadcaster it never uses while it publishes
its transforms on /tf), latched as tf2_ros' static broadcaster advertises it (simulator spec
§3: exactly the recorded interface, and nothing the robot does not send)."""

from __future__ import annotations

import importlib
import sys
import types

import pytest

from test_ainex_app_nodes import FakeRospy, Msg


def _node(rid, name, monkeypatch):
    """The node's endpoints and default publishing, its behaviour stubbed: a stub that
    publishes every stream of the node but its transform topics, so what the node sends by
    itself on those is under test."""
    rospy = FakeRospy()
    rospy.latched = {}
    real = rospy.Publisher

    def publisher(topic, cls, queue_size=10, latch=False):
        rospy.latched[topic] = latch
        return real(topic, cls, queue_size=queue_size, latch=latch)

    rospy.Publisher = publisher
    rospy.get_name = lambda: name           # its namespace (ROS_NAMESPACE) included
    monkeypatch.setitem(sys.modules, "rospy", rospy)
    srv_cls = type("Srv", (), {"_response_class": Msg})
    roslib = types.ModuleType("roslib")
    roslib.message = types.SimpleNamespace(get_message_class=lambda t: Msg,
                                           get_service_class=lambda t: srv_cls)
    monkeypatch.setitem(sys.modules, "roslib", roslib)
    monkeypatch.setitem(sys.modules, "roslib.message", roslib.message)
    monkeypatch.setenv("RSIM_ROBOT", rid)
    monkeypatch.delitem(sys.modules, "ros1_node", raising=False)
    import common
    import ros1_node

    iface = common.interface()
    streams = tuple(t["name"] for t in common.topics_of(iface, name, "out")
                    if t["type"] != "tf2_msgs/TFMessage")
    stub = type("Stub", (), {"publishes": streams, "serves": (),
                             "__init__": lambda self, node: None})
    module = importlib.import_module(f"robots.{rid}")
    monkeypatch.setattr(module, "BEHAVIOURS", {**module.BEHAVIOURS, name: stub})
    return ros1_node.Node(name), rospy, iface


@pytest.mark.parametrize("rid, name, topic, latched", [
    ("myagv", "/myagv_odometry_node", "/tf", False),
    ("rosmaster_x3_plus", "/camera/camera", "/tf_static", True)])
def test_a_node_with_no_transform_of_its_own_advertises_and_never_sends(rid, name, topic,
                                                                        latched, monkeypatch):
    node, rospy, iface = _node(rid, name, monkeypatch)
    row = next(t for t in iface["topics"] if t["name"] == topic)
    assert name in row["nodes"]
    [pub] = rospy.pubs[topic]
    assert rospy.latched[topic] is latched
    for period, fire in rospy.timers:
        fire(None)
    assert pub.sent == []
