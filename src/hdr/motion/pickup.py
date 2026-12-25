"""The scripted expert: move to the ball, clamp it, lift it.

It is told exactly where the ball is, which is what makes it an expert. A learned policy will
have to work that out for itself.
"""

import mujoco
import numpy as np

from hdr.kinematics.transforms import make_transform
from hdr.motion.reach import CONTROL_PERIOD, GRIPPER_DOWN, command_at, plan_waypoints
from hdr.sim.scene import FINGER_CLOSED, FINGER_OPEN, HOME_ARM_QPOS

BALL_AREA = ((0.35, 0.65), (-0.15, 0.15))  # where the ball may start: x range, y range
HOVER_HEIGHT = 0.15  # stop here, above the ball, before going straight down
LIFT_HEIGHT = 0.25  # height of the ball's centre once lifted

CLOSE_SPEED = 0.05  # metres per second, each finger
FIRM_SQUEEZE = 60.0  # newtons; the gripper motor tops out at 70
SQUEEZE_TIME = 0.2  # seconds the squeeze must stay firm before lifting
CLAMP_TIMEOUT = 2.0  # seconds; stop waiting if there is nothing between the jaws
HOLD_TIME = 0.5  # seconds to hold the ball in the air at the end

PHASES = ("move", "clamp", "lift", "hold", "done")


def ball_position(data: mujoco.MjData) -> np.ndarray:
    """Centre of the ball."""
    return data.geom("ball_0").xpos.copy()


def place_ball(model: mujoco.MjModel, data: mujoco.MjData, xy) -> None:
    data.joint("ball_free").qpos[:2] = xy
    mujoco.mj_forward(model, data)


def random_ball_xy(rng: np.random.Generator) -> np.ndarray:
    return np.array([rng.uniform(*limits) for limits in BALL_AREA])


def ball_is_lifted(data: mujoco.MjData) -> bool:
    """Is the ball well off the table and between the fingertips?"""
    ball = ball_position(data)
    return bool(ball[2] > LIFT_HEIGHT - 0.03 and np.linalg.norm(ball - data.site("tcp").xpos) < 0.02)


class PickupExpert:
    """Drives one pickup. Create it with the arm at home, then call `update` before every physics step."""

    def __init__(self, data: mujoco.MjData):
        x, y, z = ball_position(data)
        above, at_ball, lifted = (
            make_transform(GRIPPER_DOWN, (x, y, height)) for height in (HOVER_HEIGHT, z, LIFT_HEIGHT)
        )
        self.move_path = plan_waypoints(HOME_ARM_QPOS, [above, at_ball])
        self.lift_path = self.move_path and plan_waypoints(self.move_path[-1], [lifted])
        if not self.lift_path:
            raise ValueError(f"the ball at ({x:.2f}, {y:.2f}) is out of reach")
        self.phase = "move"
        self.phase_start = data.time
        self.firm_since = None

    def _next_phase(self, data: mujoco.MjData) -> None:
        self.phase = PHASES[PHASES.index(self.phase) + 1]
        self.phase_start = data.time

    def update(self, data: mujoco.MjData) -> None:
        """Set the arm and gripper commands for this moment."""
        elapsed = data.time - self.phase_start
        if self.phase == "move":
            data.ctrl[:7] = command_at(self.move_path, elapsed)
            data.ctrl[7] = FINGER_OPEN
            if elapsed >= len(self.move_path) * CONTROL_PERIOD:
                self._next_phase(data)
        elif self.phase == "clamp":
            data.ctrl[7] = max(FINGER_CLOSED, FINGER_OPEN - CLOSE_SPEED * elapsed)
            if self._feels_ball(data) or elapsed > CLAMP_TIMEOUT:
                self._next_phase(data)
        elif self.phase == "lift":
            data.ctrl[:7] = command_at(self.lift_path, elapsed)
            data.ctrl[7] = FINGER_CLOSED
            if elapsed >= len(self.lift_path) * CONTROL_PERIOD:
                self._next_phase(data)
        elif self.phase == "hold" and elapsed >= HOLD_TIME:
            self._next_phase(data)

    def _feels_ball(self, data: mujoco.MjData) -> bool:
        """The motor is pushing hard but the jaws are still apart, so something is between them."""
        opening = data.joint("finger_joint1").qpos[0] + data.joint("finger_joint2").qpos[0]
        if -data.actuator("gripper").force[0] < FIRM_SQUEEZE or opening < 0.01:
            self.firm_since = None
            return False
        if self.firm_since is None:
            self.firm_since = data.time
        return data.time - self.firm_since >= SQUEEZE_TIME
