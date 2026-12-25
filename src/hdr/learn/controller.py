"""Let a trained policy drive the robot, using only the wrist camera."""

import mujoco
import numpy as np
import torch

from hdr.data.demos import IMAGE_HEIGHT, IMAGE_WIDTH
from hdr.data.labels import apply_action
from hdr.kinematics.inverse import solve_ik
from hdr.kinematics.panda import forward_kinematics
from hdr.learn.model import WristPolicy
from hdr.motion.pickup import ball_position
from hdr.sim.scene import FINGER_CLOSED, FINGER_OPEN

HELD_HEIGHT = 0.13  # height of the ball's centre that counts as lifted: 10 cm off the table
HELD_TIME = 1.0  # seconds it must stay up there


def load_policy(path) -> tuple[WristPolicy, float]:
    """The network and the look-ahead time it was trained with."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    policy = WristPolicy()
    policy.load_state_dict(saved["weights"])
    return policy.eval(), saved["horizon"]


class PolicyController:
    """Look, move for one look-ahead time, look again. Call `update` before every physics step.

    The policy gets the picture and nothing else. The arm's joint angles are only used to turn
    the move it asks for into joint commands.
    """

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, renderer: mujoco.Renderer, policy, horizon: float):
        assert (renderer.height, renderer.width) == (IMAGE_HEIGHT, IMAGE_WIDTH)
        self.model, self.renderer, self.policy, self.horizon = model, renderer, policy, horizon
        self.target = forward_kinematics(data.ctrl[:7])
        self.start = self.end = data.ctrl.copy()
        self.last_look = -np.inf

    def update(self, data: mujoco.MjData) -> None:
        if data.time - self.last_look >= self.horizon - 1e-9:
            self._look_and_decide(data)
        progress = (data.time - self.last_look + self.model.opt.timestep) / self.horizon
        data.ctrl[:] = self.start + min(progress, 1.0) * (self.end - self.start)

    def _look_and_decide(self, data: mujoco.MjData) -> None:
        mujoco.mj_forward(self.model, data)
        self.renderer.update_scene(data, camera="wrist")
        image = torch.from_numpy(self.renderer.render().copy())
        with torch.inference_mode():
            action = self.policy.act(image[None])[0].double().numpy()
        target, finger = apply_action(self.target, action)
        self.start = data.ctrl.copy()
        self.end = self.start.copy()
        self.end[7] = np.clip(finger, FINGER_CLOSED, FINGER_OPEN)
        joints = solve_ik(target, self.start[:7])
        if joints is not None:  # otherwise the move is out of reach: stay put and look again
            self.target, self.end[:7] = target, joints
        self.last_look = data.time


class HeldCheck:
    """Has the ball been held in the air, between the fingertips, for long enough?"""

    def __init__(self):
        self.since = None

    def update(self, data: mujoco.MjData) -> bool:
        ball = ball_position(data)
        held = ball[2] > HELD_HEIGHT and np.linalg.norm(ball - data.site("tcp").xpos) < 0.03
        if not held:
            self.since = None
        elif self.since is None:
            self.since = data.time
        return held and data.time - self.since >= HELD_TIME
