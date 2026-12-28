"""Let a trained policy drive the robot."""

import mujoco
import numpy as np
import torch

from hdr.data.labels import apply_action
from hdr.kinematics.inverse import closest_ik
from hdr.kinematics.panda import forward_kinematics
from hdr.kinematics.transforms import make_transform, rotation_to_vector, vector_to_rotation
from hdr.learn.model import WristPolicy
from hdr.learn.points import GRIPPER, SHOWN
from hdr.learn.state import StatePolicy, state_now
from hdr.learn.state import apply_action as apply_state_action
from hdr.motion.pickup import ball_position
from hdr.motion.reach import MAX_JOINT_SPEED
from hdr.sim.scene import FINGER_CLOSED, FINGER_OPEN
from hdr.sim.sensors import HOLDING_FORCE, IMAGE_HEIGHT, IMAGE_WIDTH, body_readings

HELD_HEIGHT = 0.13  # height of the ball's centre that counts as lifted: 10 cm off the table
HELD_TIME = 1.0  # seconds it must stay up there
MAX_LEAD = (0.02, 0.2)  # metres and radians the commanded pose may be ahead of the real one


def load_policy(path) -> tuple[WristPolicy, float]:
    """The network and the look-ahead time it was trained with."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    policy = WristPolicy()
    policy.load_state_dict(saved["weights"])
    return policy.eval(), saved["horizon"]


def _near(gripper: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The commanded pose, pulled back to at most MAX_LEAD from where the gripper really is.

    Each action adds to the last command. If the gripper is stuck against something, the commands
    would otherwise pile up and end far away, even inside the table.
    """
    move = target[:3, 3] - gripper[:3, 3]
    turn = rotation_to_vector(gripper[:3, :3].T @ target[:3, :3])
    move, turn = (v * min(1.0, most / max(np.linalg.norm(v), 1e-12)) for v, most in zip((move, turn), MAX_LEAD, strict=True))
    return make_transform(gripper[:3, :3] @ vector_to_rotation(turn), gripper[:3, 3] + move)


class _Controller:
    """Look, move for one look-ahead time, look again. Call `update` before every physics step."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, horizon: float):
        self.model, self.horizon = model, horizon
        self.target = forward_kinematics(data.ctrl[:7])
        self.start = self.end = data.ctrl.copy()
        self.last_look = -np.inf

    def decide(self, data: mujoco.MjData) -> tuple[np.ndarray, float]:
        """The next gripper pose and finger position to command."""
        raise NotImplementedError

    def update(self, data: mujoco.MjData) -> None:
        if data.time - self.last_look >= self.horizon - 1e-9:
            mujoco.mj_forward(self.model, data)
            target, finger = self.decide(data)
            self.start = data.ctrl.copy()
            self.end = self.start.copy()
            self.end[7] = np.clip(finger, FINGER_CLOSED, FINGER_OPEN)
            # Go as far as the arm can. Policies sometimes ask for poses that are out of reach
            self.end[:7] = closest_ik(target, self.start[:7], MAX_JOINT_SPEED * self.horizon)
            self.target = forward_kinematics(self.end[:7])
            self.last_look = data.time
        progress = (data.time - self.last_look + self.model.opt.timestep) / self.horizon
        data.ctrl[:] = self.start + min(progress, 1.0) * (self.end - self.start)


class PolicyController(_Controller):
    """Version 1. The policy gets the wrist picture and nothing else."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, renderer: mujoco.Renderer, policy, horizon: float):
        super().__init__(model, data, horizon)
        assert (renderer.height, renderer.width) == (IMAGE_HEIGHT, IMAGE_WIDTH)
        self.renderer, self.policy = renderer, policy

    def decide(self, data: mujoco.MjData) -> tuple[np.ndarray, float]:
        self.renderer.update_scene(data, camera="wrist")
        image = torch.from_numpy(self.renderer.render().copy())
        with torch.inference_mode():
            action = self.policy.act(image[None])[0].double().numpy()
        return apply_action(self.target, action)


class StateController(_Controller):
    """Version 2. The policy gets the state: where the gripper and the object are.

    The gripper's part comes from the joint angles. `find_object(data)` returns the object's
    position and axis, and for a box its short side and sizes too: from the wrist camera with
    `hdr.vision.live.CanFinder`, or from the simulator.
    """

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, policy: StatePolicy, horizon: float, find_object):
        super().__init__(model, data, horizon)
        self.policy, self.find_object = policy, find_object

    def decide(self, data: mujoco.MjData) -> tuple[np.ndarray, float]:
        sensed = body_readings(self.model, data)
        gripper = forward_kinematics(sensed["joint_angles"])
        held = sensed["grip_force"] > HOLDING_FORCE
        seen = self.look(data, gripper, sensed["finger_positions"].sum(), held)
        with torch.inference_mode():
            action = self.policy.act(*(torch.as_tensor(x, dtype=torch.float32)[None] for x in seen))[0].double().numpy()
        return apply_state_action(_near(gripper, self.target), action)[0], self.finger(action[6])

    def look(self, data, gripper, opening, held) -> tuple[np.ndarray, ...]:
        """What the policy gets."""
        return (state_now(gripper, opening, held, *self.find_object(data)),)

    def finger(self, output: float) -> float:
        """Each finger's command, from the policy's last output: here the width between the jaws."""
        return output / 2


class PointController(StateController):
    """The policy gets the object's points (points.py). `find_object.cloud(data)` gives them in the robot's frame."""

    def look(self, data, gripper, opening, held) -> tuple[np.ndarray, ...]:
        points = (self.find_object.cloud(data)[:SHOWN] - gripper[:3, 3]) @ gripper[:3, :3]
        return points, state_now(gripper, opening, held, gripper[:3, 3])[GRIPPER]

    def finger(self, output: float) -> float:
        """Grip or let go. To grip is to close until something stops the jaws; the motor's force is capped."""
        return FINGER_CLOSED if output > 0.5 else FINGER_OPEN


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
