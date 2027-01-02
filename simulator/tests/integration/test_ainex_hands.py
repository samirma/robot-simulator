"""The AiNex's hands hold what they close on (robot specification ainex.md, Hands; import.md,
adaptation 9): a 23 mm stick, 0.54 m long and 128 g, lying across the hand, with the robot
standing, with the stick's weight turned every way, and over a walk of half a metre. Each engine
runs the trials (`ainex_hold.py`) with its own MuJoCo, under its default scene's solver options:
with MuJoCo's default options the stick settles into the bend of the fingers wherever it is
gripped, and a hand that cannot hold it at their tips goes unnoticed."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from conftest import SIM, engine_ready

TRIALS = [f"{side} {what}" for side in "rl" for what in (
    "standing", "walking", *(f"weight along {sign}{axis}" for axis in "xyz" for sign in "+-"))]
#: how far the stick may move and turn in the closed hand (mm, degrees)
LIMITS = {"bend": (3.0, 2.0), "tips": (10.0, 10.0)}


@pytest.fixture(scope="module", params=[("molmospaces", "ithor:1"), ("robocasa", "robocasa:1-1")],
                ids=lambda p: p[0])
def held(request):
    engine, scene = request.param
    if not engine_ready(engine):
        pytest.skip(f"{engine} is not set up")
    script = Path(__file__).parent / "ainex_hold.py"
    cmd = (f'source "{SIM / engine / "env.sh"}" >/dev/null; '
           f'exec "{SIM / engine / ".venv" / "bin" / "python"}" "{script}" {engine} {scene}')
    out = subprocess.run(["bash", "-c", cmd], capture_output=True, stdin=subprocess.DEVNULL,
                         text=True, timeout=900, env=dict(os.environ))
    assert out.returncode == 0, out.stderr[-3000:]
    return json.loads(out.stdout.splitlines()[-1])


@pytest.mark.parametrize("trial", TRIALS)
@pytest.mark.parametrize("seat", LIMITS)
def test_the_hand_holds_the_stick(held, seat, trial):
    got = held[f"{seat} {trial}"]
    moved, turned = LIMITS[seat]
    assert got["moved_mm"] < moved and got["turned_deg"] < turned, got
    if trial.endswith("walking"):
        assert got["walked_m"] > 0.5 and abs(got["sunk_m"]) < 0.02, got
