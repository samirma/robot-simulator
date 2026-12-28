"""How a simulated ROS 1 node sends (ros1_node.py, without ROS): at once to every subscriber.
robot_pose_ekf subscribes with roscpp's default transport hints, whose connection header says
`tcp_nodelay=0`; rospy then leaves Nagle's algorithm on, and one stall can turn a 100 Hz
/odom into lasting bursts 40 ms apart (simulator spec §5: no gap over three recorded
periods)."""

from __future__ import annotations

import socket
import sys
import types

import pytest

from test_ainex_app_nodes import FakeRospy


def _configure_pub_socket(sock, is_tcp_nodelay):
    """rospy's own (ros_comm 1.17.0, rospy/impl/tcpros_pubsub.py L102-L115)."""
    if is_tcp_nodelay:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


@pytest.mark.parametrize("asked", [False, True])
def test_a_node_sends_at_once_whatever_the_subscriber_asked(asked, monkeypatch):
    rospy = FakeRospy()
    rospy.spin = lambda: None
    pubsub = types.SimpleNamespace(_configure_pub_socket=_configure_pub_socket)
    impl = types.ModuleType("rospy.impl")
    impl.tcpros_pubsub = pubsub
    roslib = types.ModuleType("roslib")
    roslib.message = types.ModuleType("roslib.message")
    for name, module in (("rospy", rospy), ("rospy.impl", impl), ("roslib", roslib),
                         ("roslib.message", roslib.message)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(sys.modules, "ros1_node", raising=False)
    import ros1_node

    monkeypatch.setattr(ros1_node, "Node", lambda name: name)
    monkeypatch.setattr(sys, "argv", ["ros1_node.py", "/myagv_odometry_node"])
    ros1_node.main()
    with socket.socket() as sock:
        # as rospy's topic_connection_handler configures a new subscriber's connection
        pubsub._configure_pub_socket(sock, asked)
        assert sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY) != 0
