"""view.sh refuses unknown robot ids before serving anything (console spec §1.1, §4)."""

import os
import subprocess

import pytest

from robot_console import view

CONSOLE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ACCEPTED = "Accepted ids: myagv, ainex, rosmaster_x3_plus, rebot_b601_rs, so101\n"     # the whole list


@pytest.mark.parametrize("rid", ["turtlebot", "so100"])
def test_view_refuses_unknown_robot_ids(rid, capsys):
    assert view.main(["--robot", rid, "--no-open"]) == 2              # returns before binding a port
    err = capsys.readouterr().err
    assert f"unknown robot id '{rid}'" in err and ACCEPTED in err


@pytest.mark.parametrize("rid", ["myagv", "ainex", "rosmaster_x3_plus"])
def test_view_refuses_a_namespace_where_the_hardware_documents_none(rid, capsys):
    """Console spec §1.1: only the arms' hardware interfaces (rebot_b601_rs, so101) are namespace-configurable."""
    assert view.main(["--robot", rid, "--namespace", "robot1", "--no-open"]) == 2
    assert "no namespace override" in capsys.readouterr().err


@pytest.mark.parametrize("rid", ["turtlebot", "so100"])
def test_view_launcher_refuses_unknown_robot_ids(rid):
    r = subprocess.run([os.path.join(CONSOLE, "view.sh"), "--robot", rid, "--no-open"],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 2, r.stderr
    assert f"unknown robot id '{rid}'" in r.stderr and ACCEPTED in r.stderr
