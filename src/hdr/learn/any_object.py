"""Teach the robot to pick up any object that fits in a box and in its jaws, and count how often it works.

The same steps as for the soup can (can.py and get_ready.py), with a box in place of the can.
"""

from dataclasses import dataclass, replace

import mujoco
import numpy as np

from hdr.data.dexycb import FRAMES_PER_SECOND
from hdr.kinematics.panda import forward_kinematics
from hdr.kinematics.transforms import make_transform, rot_z
from hdr.learn.can import AHEAD, HELD_TIME, HORIZON, KNOCKED, LIFTED, SHIFT, TIME_LIMIT
from hdr.learn.controller import PointController, StateController
from hdr.learn.get_ready import ReadyController
from hdr.learn.points import PointPolicy
from hdr.learn.state import BOX_STATE_SIZE, Motion, StatePolicy
from hdr.motion.reach import plan_waypoints
from hdr.retarget.hand_to_gripper import as_demo, box_item, grips, retarget
from hdr.retarget.replay import build_scene, start_replay, try_clip
from hdr.sim.scene import Item
from hdr.sim.sensors import HOLDING_FORCE, grip_force
from hdr.vision.picked import box_points

FULL_SPEED = AHEAD / FRAMES_PER_SECOND  # seconds per action for the policy that sees points: as long as the person took
CLEARANCE = 0.05  # metres the gripper must stay from the box's surface while getting ready
PLACES = np.array([[0.42, -0.2], [0.65, 0.2]])  # metres; where put_down puts things: from, to
SETTLING, STILL = (0.5, 5.0), 0.02  # seconds at least and at most; m/s and rad/s that count as lying still
IN_HAND = 0.02  # metres from the gripper to the box's surface, at most, for it to count as held


@dataclass(frozen=True)
class Start:
    """How one pickup begins."""

    gripper: np.ndarray  # 4x4 pose when the robot can first follow the hand
    box: np.ndarray  # 4x4 pose, with x along the longest side and z along the shortest
    sizes: np.ndarray  # (3,) side lengths, longest first


@dataclass(frozen=True)
class Lesson:
    name: str
    motion: Motion
    start: Start
    copied: bool = True  # whether the robot lifts the object by copying the person


def make_lesson(clip, sizes, cloud: np.ndarray | None = None) -> Lesson | None:
    """The pickup as a lesson, or None if the hand is not seen before it moves the object.

    If the robot cannot lift the box by copying the person, there is still something to learn from how they
    reached. But the robot should not begin where they did: see `copied`.
    With `cloud`, the object's points in its own frame, the lesson also says when the person grips.
    """
    try:
        result = try_clip(clip, box_points(sizes), sizes)
        seen, poses, first = result.motion, None, 0
        if result.lifted:
            poses, first = result.plan.poses, result.plan.start
        else:
            seen = retarget(clip, box_points(sizes), False, sizes)  # the way the hand really pointed
    except ValueError:
        return None
    motion = as_demo(seen, poses)
    if cloud is not None:
        motion = replace(motion, grips=grips(clip, cloud, seen))
    return Lesson(clip.name, motion, Start(motion.grippers[first], seen.object_start, np.asarray(sizes)), result.lifted)


def from_surface(point, box: np.ndarray, sizes) -> float:
    """Metres from a point to a box. Zero inside it."""
    inside = np.abs(box[:3, :3].T @ (point - box[:3, 3])) - np.asarray(sizes) / 2
    return float(np.linalg.norm(np.maximum(inside, 0)))


def _lie(axes: np.ndarray, sizes) -> tuple[float, np.ndarray]:
    """How a box lies: the way its longest level side points (radians), and its height, length and width."""
    up = int(np.abs(axes[2]).argmax())
    long, short = (side for side in range(3) if side != up)  # sizes are sorted, longest first
    return np.arctan2(axes[1, long], axes[0, long]), np.asarray(sizes)[[up, long, short]]


def ready_poses(starts: list[Start], position, long_side, short_side, sizes) -> list[np.ndarray]:
    """Gripper poses to start from, the best first: where the person's hand began, seen from a box like this."""
    direction, shape = _lie(np.column_stack([long_side, np.cross(short_side, long_side), short_side]), sizes)
    bearing, distance = np.arctan2(position[1], position[0]), np.hypot(*position[:2])
    found = []
    for start in starts:
        theirs, their_shape = _lie(start.box[:3, :3], start.sizes)
        swing = bearing - np.arctan2(start.box[1, 3], start.box[0, 3])
        for turn in (direction - theirs, direction - theirs + np.pi):  # a box is the same after half a turn
            extra = abs((turn - swing + np.pi) % (2 * np.pi) - np.pi)
            unlike = extra * distance + abs(distance - np.hypot(*start.box[:2, 3])) + np.abs(shape - their_shape).sum()
            around = make_transform(rot_z(turn), (*position[:2], 0)) @ make_transform(position=(*-start.box[:2, 3], 0))
            found.append((unlike, around @ start.gripper))
    return [pose for _, pose in sorted(found, key=lambda pair: pair[0])]


def plan_to_start(joints, starts, position, long_side, short_side, sizes) -> list[np.ndarray] | None:
    box = make_transform(np.column_stack([long_side, np.cross(short_side, long_side), short_side]), position)
    for pose in ready_poses(starts, position, long_side, short_side, sizes):
        path = plan_waypoints(joints, [pose])
        if path and min(from_surface(forward_kinematics(q)[:3, 3], box, sizes) for q in path) > CLEARANCE:
            return path
    return None


def load_weights(weights: dict) -> StatePolicy | PointPolicy:
    """The policy that these weights belong to: one that sees a box, or one that sees points."""
    policy = PointPolicy() if "point_mean" in weights else StatePolicy(size=BOX_STATE_SIZE)
    policy.load_state_dict(weights)
    return policy.eval()


def get_ready(model, data, policy, find, starts) -> ReadyController:
    """Moves to where a person's hand would start, then lets the policy drive with what it needs to see."""
    drive, horizon = (PointController, FULL_SPEED) if isinstance(policy, PointPolicy) else (StateController, HORIZON)
    return ReadyController(model, data, policy, horizon, find, starts, plan_to_start, drive)


class BoxHeld:
    """Has the box been held up in the air for long enough? Create it with the box on the table."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, sizes, name: str = "box"):
        self.model, self.sizes, self.name, self.since = model, sizes, name, None
        self.start = self._box(data)
        self.gripped = self.knocked = False

    def _box(self, data) -> np.ndarray:
        body = data.body(self.name)
        return make_transform(body.xmat.reshape(3, 3).copy(), body.xpos.copy())

    def update(self, data: mujoco.MjData) -> bool:
        box = self._box(data)
        if not self.gripped:
            self.gripped = grip_force(self.model, data) > HOLDING_FORCE
            turned = (np.trace(box[:3, :3].T @ self.start[:3, :3]) - 1) / 2
            self.knocked |= bool(turned < np.cos(KNOCKED))
        near = from_surface(data.site("tcp").xpos, box, self.sizes) < IN_HAND
        held = near and box[2, 3] - self.start[2, 3] > LIFTED
        self.since = (data.time if self.since is None else self.since) if held else None
        return bool(held and data.time - self.since >= HELD_TIME)


@dataclass(frozen=True)
class _Scene:
    object_start: np.ndarray
    item: Item


def put_down(item: Item, sizes, rng: np.random.Generator, ups=(0, 1, 2)) -> Start:
    """The object at a random place on the table and turned at random, once it lies still.

    `ups` are the sides of its box that may point up, to draw from: 0 is the longest, 2 the shortest.
    """
    model = None
    for _ in range(50):
        up, turn = rng.choice(ups), rot_z(rng.uniform(0, 2 * np.pi))
        axes = turn @ np.roll(np.eye(3), up + 1, axis=1)  # axis number `up` points up
        scene = _Scene(make_transform(axes, (*rng.uniform(*PLACES), sizes[up] / 2)), item)
        if model is None:
            model, data = build_scene(scene)
        else:
            start_replay(model, data, scene)
        body, speed = data.body(item.name), data.joint(f"{item.name}_free").qvel
        while data.time < SETTLING[1] and (data.time < SETTLING[0] or np.abs(speed).max() > STILL):
            mujoco.mj_step(model, data)
        inside = (body.xpos[:2] > PLACES[0]).all() and (body.xpos[:2] < PLACES[1]).all()
        if inside and np.abs(speed).max() <= STILL:
            return Start(np.eye(4), make_transform(body.xmat.reshape(3, 3).copy(), body.xpos.copy()), np.asarray(sizes))
    raise RuntimeError(f"{item.name} keeps rolling away")


def try_pickup(policy, starts: list[Start], test: Start, seed: int, make_finder=None, item: Item | None = None, shift: float = SHIFT) -> str:
    """One attempt at the test's box, moved up to `shift` metres each way. Returns "clean", "knocked" or "missed".

    `item` is the real object to put there. Without one, it is a plain box.

    `make_finder(model)` gives the robot's own way of finding the box, such as BoxFinder.
    Without it, the simulator tells the robot where the box is and how big.
    """
    box = test.box.copy()
    box[:2, 3] += np.random.default_rng([77, seed]).uniform(-shift, shift, 2)
    scene = _Scene(box, item or box_item(test.sizes))
    model, data = build_scene(scene)
    start_replay(model, data, scene)
    body, held = data.body("box"), BoxHeld(model, data, test.sizes)

    def told(data):
        axes = body.xmat.reshape(3, 3)
        return body.xpos.copy(), axes[:, 0].copy(), axes[:, 2].copy(), test.sizes

    find = make_finder(model) if make_finder else told
    controller = get_ready(model, data, policy, find, starts)
    while data.time < TIME_LIMIT:
        try:
            controller.update(data)
        except ValueError:  # it found no object
            return "missed"
        mujoco.mj_step(model, data)
        if held.update(data):
            return "knocked" if held.knocked else "clean"
    return "missed"


def practice(policy, start: Start, tries: int = 8) -> bool:
    """Does the policy lift this box cleanly, at least half the time, from where this person's hand started?

    Nothing is learned here. It only tells which people's starts the robot may use.
    """
    return sum(try_pickup(policy, [start], start, 1000 + i) == "clean" for i in range(tries)) >= tries / 2
