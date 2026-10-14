"""The AiNex controller board as a second process opens it for its outputs alone: a drop-in
for the vendor's `ros_robot_controller.ros_robot_controller_sdk` whose `Board` is
`ainex_board.Outputs`, injected by `run_with_fakes.py` so joystick_control.py runs unchanged.
That node opens the board (ainex_sdk's Board, joystick_control.py#L21) only to sound the
buzzer when start is pressed (#L131); the simulation reproduces no sound, so the board takes
the command and does nothing, as the board node's own simulated board does. It needs no link
to the simulation and drives no servo: the servos are the board node's.
"""

from __future__ import annotations

from ainex_board import Outputs as Board  # noqa: F401
