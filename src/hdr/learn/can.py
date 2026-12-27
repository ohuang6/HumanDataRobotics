"""Teach the robot to pick up the soup can from human clips, and count how often it works."""

from dataclasses import dataclass

import mujoco
import numpy as np

from hdr.data.dexycb import FRAMES_PER_SECOND
from hdr.learn.get_ready import ReadyController
from hdr.learn.state import Motion
from hdr.retarget.hand_to_gripper import is_held
from hdr.retarget.replay import SLOWDOWN, build_scene, start_replay, try_clip
from hdr.sim.sensors import HOLDING_FORCE, grip_force

AHEAD = 6  # frames each action looks ahead: 200 ms of the person's time
HORIZON = AHEAD / FRAMES_PER_SECOND * SLOWDOWN  # seconds the robot takes to do it
TIME_LIMIT = 20.0  # seconds, of which up to 6 go to getting ready
LIFTED, HELD_TIME = 0.10, 1.0  # metres off its starting height, and for how long
IN_HAND = 0.07  # metres from the gripper to the can's middle, at most, for it to count as held
KNOCKED = np.radians(20)  # tipping or turning the can this far before gripping it counts as knocking it
SHIFT = 0.07  # metres the can is moved from where the person had it, at most, each way


@dataclass(frozen=True)
class Lesson:
    """One human clip the robot can learn from."""

    name: str
    motion: Motion
    can_start: np.ndarray  # 4x4 pose of the can
    first_pose: np.ndarray  # 4x4 pose of the gripper when the robot can first follow the hand


def make_lesson(clip, points) -> Lesson | str:
    """The clip as a lesson, or why it is no use.

    A clip counts only if the robot lifts the can by copying it, at the hand's angle or straight
    down. That weeds out badly tracked hands without looking at any labels. The lesson teaches
    whichever angle worked, preferring the hand's.
    """
    result = try_clip(clip, points)
    if not result.lifted:
        return result.how
    seen, plan = result.motion, result.plan
    motion = Motion(plan.poses, seen.widths, seen.object_poses[:, :3, 3], seen.object_poses[:, :3, 2], is_held(seen))
    return Lesson(clip.name, motion, seen.object_start, plan.poses[plan.start])


class CanHeld:
    """Has the can been held up in the air for long enough? Create it with the can on the table.

    `knocked` says whether the robot tipped or turned the can before it first got a grip.
    """

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        self.model, self.start_height, self.since = model, data.geom("can_0").xpos[2].copy(), None
        self.start_axis = self._axis(data)
        self.gripped = self.knocked = False

    @staticmethod
    def _axis(data) -> np.ndarray:
        return data.geom("can_0").xmat.reshape(3, 3)[:, 2].copy()

    def update(self, data: mujoco.MjData) -> bool:
        can = data.geom("can_0").xpos
        if not self.gripped:
            self.gripped = grip_force(self.model, data) > HOLDING_FORCE
            self.knocked |= bool(self._axis(data) @ self.start_axis < np.cos(KNOCKED))
        held = can[2] - self.start_height > LIFTED and np.linalg.norm(can - data.site("tcp").xpos) < IN_HAND
        self.since = (data.time if self.since is None else self.since) if held else None
        return bool(held and data.time - self.since >= HELD_TIME)


@dataclass(frozen=True)
class _Start:
    object_start: np.ndarray


def try_pickup(policy, starts, lesson: Lesson, seed: int, make_finder=None, watch=lambda data: None) -> str:
    """One attempt, with the can lying as in the lesson but moved up to 7 cm each way.

    Returns "clean", "knocked" (picked up, but knocked first) or "missed". `starts` are the poses
    the robot may get ready in. With none, the policy starts from home.

    `make_finder(model)` gives the robot's own way of finding the can. Without it, the simulator
    tells the robot where the can is.
    """
    can = lesson.can_start.copy()
    can[:2, 3] += np.random.default_rng([77, seed]).uniform(-SHIFT, SHIFT, 2)
    model, data = build_scene(_Start(can))
    start_replay(model, data, _Start(can))

    geom = data.geom("can_0")
    find = make_finder(model) if make_finder else lambda data: (geom.xpos.copy(), geom.xmat.reshape(3, 3)[:, 2].copy())
    controller = ReadyController(model, data, policy, HORIZON, find, starts)
    held = CanHeld(model, data)
    while data.time < TIME_LIMIT:
        try:
            controller.update(data)
        except ValueError:  # the can was not in view at the start
            return "missed"
        mujoco.mj_step(model, data)
        watch(data)
        if held.update(data):
            return "knocked" if held.knocked else "clean"
    return "missed"


def practice(policy, lesson: Lesson, tries: int = 8) -> bool:
    """Does the policy pick the can up cleanly, at least half the time, from where this person's hand started?

    Nothing is learned here. It only tells which people's starts the robot may use.
    """
    start = np.array([[lesson.first_pose, lesson.can_start]])
    return sum(try_pickup(policy, start, lesson, 1000 + i) == "clean" for i in range(tries)) >= tries / 2
