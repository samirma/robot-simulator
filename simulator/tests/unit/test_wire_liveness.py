"""A ROS 1 wire's node liveness check (supervisor.ros1_lost_nodes): a node is lost when the
master no longer lists it or no process answers behind its XML-RPC server; one that only
answers late (a busy node, a stalled host) is not lost."""

import socket
import threading
import time
from xmlrpc.server import SimpleXMLRPCServer

import pytest

import supervisor


def serve(funcs):
    srv = SimpleXMLRPCServer(("127.0.0.1", 0), logRequests=False, allow_none=True)
    for name, f in funcs.items():
        srv.register_function(f, name)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def closed_port_uri():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return f"http://127.0.0.1:{port}"


@pytest.fixture
def graph(monkeypatch):
    """A master with a live node, a slow node (replies after the 3 s timeout), a dead node
    (registered, nothing listening) and nothing else registered."""
    live, live_uri = serve({"getPid": lambda caller: [1, "", 42]})

    def slow_pid(caller):
        time.sleep(4.0)
        return [1, "", 43]

    slow, slow_uri = serve({"getPid": slow_pid})
    nodes = {"/live": live_uri, "/slow": slow_uri, "/dead": closed_port_uri()}

    def lookup(caller, name):
        return [1, "", nodes[name]] if name in nodes else [-1, "unknown node", ""]

    master, master_uri = serve({"lookupNode": lookup})
    monkeypatch.setattr(supervisor, "MASTER_URI", master_uri)
    yield
    for s in (live, slow, master):
        s.shutdown()


def test_live_and_late_nodes_are_not_lost(graph):
    assert supervisor.ros1_lost_nodes(["/live", "/slow"]) == []


def test_dead_and_unregistered_nodes_are_lost(graph):
    assert supervisor.ros1_lost_nodes(["/live", "/dead", "/gone"]) == ["/dead", "/gone"]


def test_a_master_that_answers_late_loses_nothing(monkeypatch):
    def slow_lookup(caller, name):
        time.sleep(4.0)
        return [-1, "", ""]

    master, uri = serve({"lookupNode": slow_lookup})
    monkeypatch.setattr(supervisor, "MASTER_URI", uri)
    try:
        assert supervisor.ros1_lost_nodes(["/driver_node"]) == []
    finally:
        master.shutdown()
