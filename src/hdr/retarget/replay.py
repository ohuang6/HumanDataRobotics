"""Plan and play a human's gripper motion on our robot, with the same can in the same place."""

from dataclasses import dataclass, replace

import mujoco
import numpy as np

from hdr.kinematics.inverse import solve_ik
from hdr.kinematics.transforms import make_transform
from hdr.motion.reach import CONTROL_PERIOD, MAX_JOINT_SPEED, command_at, plan_waypoints
from hdr.data.dexycb import Clip
from hdr.retarget.hand_to_gripper import MAX_OPENING, GripperMotion, retarget
from hdr.sim.scene import FINGER_OPEN, HOME_ARM_QPOS, build_model, reset

SLOWDOWN = 2.0  # people move faster than we want the robot to
HOLD_TIME = 0.7  # seconds to keep holding at the end
NEAREST_START = 0.33  # metres in front of the base; the person's hand starts closer than this
HALF_TURN = np.diag([-1.0, -1.0, 1.0, 1.0])  # swaps the two fingers, which changes nothing
LIFTED_HEIGHT = 0.10  # metres the object must end up above where it started


@dataclass(frozen=True)
class Plan:
    commands: list[np.ndarray]  # 7 joints and a finger, one row per CONTROL_PERIOD
    frames: list[float]  # the clip's frame that each row copies
    poses: np.ndarray  # the gripper poses it follows; the jaws may be swapped compared with the motion's
    start: int  # the first of those poses that the robot goes to


@dataclass(frozen=True)
class Result:
    lifted: bool
    how: str  # how the gripper was pointed, or why the clip was not usable
    motion: GripperMotion | None = None
    plan: Plan | None = None
    height: float = 0.0


def try_clip(clip: Clip, points: np.ndarray, sizes=None) -> Result:
    """Copy the person. Point the gripper the way the hand pointed, or straight down if that fails.

    `sizes` are the side lengths of the object's box, for anything but the can."""
    result = Result(False, "the arm cannot follow the hand")
    for how, point_down in (("same angle as the hand", False), ("straight down", True)):
        motion = retarget(clip, points, point_down, sizes)
        if motion.grasp_width > MAX_OPENING:
            return Result(False, f"held where it is {motion.grasp_width * 1000:.0f} mm wide; the jaws open {MAX_OPENING * 1000:.0f}")
        plan = plan_replay(motion)
        if plan is None:
            continue
        height = replay(*build_scene(motion), plan)
        if height > LIFTED_HEIGHT:
            return Result(True, how, motion, plan, height)
        result = Result(False, "the object was not lifted", motion, plan, height)
    return result


def plan_replay(motion: GripperMotion) -> Plan | None:
    """From home to the first pose the robot can start from, then along with the hand.

    None if the robot cannot do it.
    """
    in_reach = np.flatnonzero(motion.poses[:, 0, 3] > NEAREST_START)
    for start in in_reach[in_reach < motion.grasp_frame - 3][::2]:
        for poses in (motion.poses, motion.poses @ HALF_TURN):
            if plan := _plan_from(start, poses, motion):
                return plan
    return None


def _plan_from(start: int, poses: np.ndarray, motion: GripperMotion) -> Plan | None:
    approach = plan_waypoints(HOME_ARM_QPOS, [poses[start]])
    if approach is None:
        return None
    commands = [np.append(q, FINGER_OPEN) for q in approach]
    frames = [float(motion.first_frame + start)] * len(commands)
    q = approach[-1]
    before = np.append(q, motion.openings[start] / 2)
    for i in range(start + 1, len(poses)):
        q = solve_ik(poses[i], q)
        if q is None:
            return None
        after = np.append(q, motion.openings[i] / 2)
        seconds = (motion.times[i] - motion.times[i - 1]) * SLOWDOWN
        seconds = max(seconds, np.abs(after[:7] - before[:7]).max() / MAX_JOINT_SPEED)
        if seconds > 0.5:  # the arm would have to swing right round to follow
            return None
        steps = max(1, round(seconds / CONTROL_PERIOD))
        for s in np.linspace(0, 1, steps + 1)[1:]:
            commands.append(before + s * (after - before))
            frames.append(motion.first_frame + i - 1 + s)
        before = after
    return Plan(commands, frames, poses, start)


def build_scene(motion: GripperMotion) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Our robot, with the object standing or lying where the person found it."""
    model = build_model((replace(motion.item, xy=(0.5, 0.0)),))
    data = mujoco.MjData(model)
    start_replay(model, data, motion)
    return model, data


def start_replay(model: mujoco.MjModel, data: mujoco.MjData, motion: GripperMotion) -> None:
    reset(model, data)
    middle = motion.item.shapes[0].z if motion.item.shapes else 0.0  # how far the object's middle is from its origin
    base = motion.object_start @ make_transform(position=(0, 0, -middle))
    quaternion = np.zeros(4)
    mujoco.mju_mat2Quat(quaternion, base[:3, :3].ravel())
    joint = data.joint(f"{motion.item.name}_free")
    joint.qpos[:3], joint.qpos[3:] = base[:3, 3], quaternion
    mujoco.mj_forward(model, data)


def replay(model, data, plan: Plan, after_step=lambda: None) -> float:
    """Play the plan. Returns how far the object ended up above where it started, in metres."""
    thing = data.geom(f"{model.body(model.nbody - 1).name}_0")  # the object is added last
    start_height, start_time = thing.xpos[2].copy(), data.time
    while (elapsed := data.time - start_time) < len(plan.commands) * CONTROL_PERIOD + HOLD_TIME:
        data.ctrl[:] = command_at(plan.commands, elapsed)
        mujoco.mj_step(model, data)
        after_step()
    return float(thing.xpos[2] - start_height)
