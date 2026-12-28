"""Before the policy starts, bring the gripper to where a person's hand would start.

The policy only knows states like the ones in the human clips. There, the hand already points
sideways when it reaches for a standing can, but the robot's home pose points straight down. So:

    1. Look at the can from home.
    2. Swing each clip around the robot's base, as if the person had stood elsewhere at the table.
       Use the clip whose can ends up most like this one.
    3. Go to where that person's hand started, seen from the can. Then hand over to the policy.
"""

import mujoco
import numpy as np

from hdr.kinematics.panda import forward_kinematics
from hdr.kinematics.transforms import make_transform, rot_z
from hdr.learn.controller import StateController
from hdr.motion.reach import CONTROL_PERIOD, command_at, plan_waypoints

CLEARANCE = 0.10  # metres the gripper must stay from the can's middle on the way


def _is_standing(axis) -> bool:
    return abs(axis[2]) > 0.7


def ready_poses(starts, position, axis) -> list[np.ndarray]:
    """Gripper poses to start from, the best first.

    `starts` is (clips, 2, 4, 4): the gripper's and the can's pose when each clip begins.
    `position` and `axis` say where the can is now. A can has no front or back, so a lying one
    matches a clip in two ways, half a turn apart.
    """
    bearing, distance = np.arctan2(position[1], position[0]), np.hypot(*position[:2])
    found = []
    for gripper, can in np.asarray(starts):
        if _is_standing(can[:3, 2]) != _is_standing(axis):
            continue
        swing = bearing - np.arctan2(can[1, 3], can[0, 3])
        turns = [swing]
        if not _is_standing(axis):
            turn = np.arctan2(axis[1], axis[0]) - np.arctan2(can[1, 2], can[0, 2])
            turns = [turn, turn + np.pi]
        for turn in turns:
            # Metres between this can and the clip's, after swinging the clip around the base
            extra = abs((turn - swing + np.pi) % (2 * np.pi) - np.pi)
            unlike = extra * distance + abs(distance - np.hypot(*can[:2, 3]))
            around_can = make_transform(rot_z(turn), (*position[:2], 0)) @ make_transform(position=(*-can[:2, 3], 0))
            found.append((unlike, around_can @ gripper))
    return [pose for _, pose in sorted(found, key=lambda pair: pair[0])]


def plan_to_start(joints, starts, position, axis) -> list[np.ndarray] | None:
    """Joint angles, one row per CONTROL_PERIOD, to the best starting pose the arm can safely get to."""
    for pose in ready_poses(starts, position, axis):
        path = plan_waypoints(joints, [pose])
        if path and min(np.linalg.norm(forward_kinematics(q)[:3, 3] - position) for q in path) > CLEARANCE:
            return path
    return None


class ReadyController:
    """Get ready, then let the policy drive. Call `update` before every physics step.

    If no clip gives a pose the arm can get to, the policy starts from where the robot is.
    """

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, policy, horizon: float, find_object, starts, plan=plan_to_start, drive=StateController):
        self.model, self.policy, self.horizon, self.find_object, self.starts = model, policy, horizon, find_object, starts
        self.plan, self.drive, self.path, self.driver = plan, drive, None, None
        self.began = data.time

    def update(self, data: mujoco.MjData) -> None:
        if self.path is None:
            mujoco.mj_forward(self.model, data)
            self.path = self.plan(data.ctrl[:7].copy(), self.starts, *self.find_object(data)) or []
        if self.driver is None and data.time - self.began >= len(self.path) * CONTROL_PERIOD:
            self.driver = self.drive(self.model, data, self.policy, self.horizon, self.find_object)
        if self.driver:
            self.driver.update(data)
        else:
            data.ctrl[:7] = command_at(self.path, data.time - self.began)
