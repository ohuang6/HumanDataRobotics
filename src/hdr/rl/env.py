"""The world the robot tries things in: a table with one object on it.

    env = PickupEnv()
    points, gripper = env.reset()
    (points, gripper), reward, done = env.step([0, 0, 0.02, 0, 0, 0, 0])  # 2 cm forward along the gripper

Every try has another object (objects.py), at a random place, on a random side and turned at random. The robot starts
in a random pose above the table. It sees the same as in the imitation project (learn/points.py), plus how open it is:

    points     (128, 3) on the object's surface, seen from the gripper, in metres
    gripper    (6,) up (3), height, opening, held

With `PickupEnv(cameras=True)` the points come from the robot's own depth cameras, like on a real robot. Every score we
report is measured like that. Without it they are worked out from the object's exact place in the simulator: those
points that the cameras could see. A real robot could not do that, but it is much faster, so we practice with it.
"""

import mujoco
import numpy as np

from hdr.kinematics.inverse import closest_ik, solve_ik
from hdr.kinematics.panda import forward_kinematics
from hdr.kinematics.transforms import make_transform, rot_z, rotation_to_vector, vector_to_rotation
from hdr.learn.points import SHOWN
from hdr.learn.state import state_now
from hdr.motion.reach import MAX_JOINT_SPEED
from hdr.rl.objects import MADE_UP, NAME, Thing, made_up, scanned, seen_kinds
from hdr.sim.scene import ARM_JOINTS, FINGER_CLOSED, FINGER_OPEN, HOME_ARM_QPOS, build_model, reset
from hdr.sim.sensors import FINGERS, HOLDING_FORCE, body_readings
from hdr.vision.depth_box import FEWEST, STANDS_OUT, BoxFinder
from hdr.vision.live import HEIGHT, WIDTH

STEP = 0.2  # seconds each action takes
GRIPPER = [6, 7, 8, 9, 10, 11]  # where the gripper's own numbers are in a state of learn/state.py
DEPTH_NOISE = 0.01  # how far off the depth cameras are, as in the imitation project
TIME_LIMIT = 10.0  # seconds; then the try is over
HOLD = 1.0  # seconds the object must stay up, HIGHEST or more off the table, to count as picked up

# The reward: how much each kind of progress is worth
REACH = 2.0  # per metre closer to the object's middle; about 1 in all
GRAB = 1.0  # for having the object squeezed between the fingers
LIFT = 20.0  # per metre off the table while holding it; 2 in all
HIGHEST = 0.10  # metres; lifting further than this earns nothing more
SUCCESS = 2.0  # once, for having held it up long enough
GAP = 0.005  # metres between the fingers, at least, to count as grabbed: fully shut means there is nothing in between
SLIP = 0.01  # metres the object may shift in the hand during one step and still count as moving along with it

# What moving costs, so that it takes the direct way. Small next to the 6 points of a pickup
MOVING = 0.1  # per metre the gripper moves
TURNING = 0.1  # per radian it turns
SWITCHING = 0.05  # every time it closes or opens

# How a try starts: somewhere between these, in metres (x, y) for the object and (x, y, z) for the gripper
NEAREST, FARTHEST = (0.35, -0.3), (0.65, 0.3)
LOWEST_START, HIGHEST_START = (0.30, -0.3, 0.10), (0.65, 0.3, 0.50)
MOST_TILT = np.radians(45)  # of the gripper, away from straight down
SETTLING, STILL = 1.0, 0.02  # seconds the object gets to come to rest; m/s and rad/s that count as resting

HIDES = 0.005  # metres; something this much closer to the camera than a point hides it
DRAWN = np.array([1, 1, 1, 0, 0, 0], np.uint8)  # the groups of shapes that show up in a picture


def from_gripper(model, data, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What the policy gets: the points, from the robot's frame to the gripper's, and the 6 gripper numbers."""
    sensed = body_readings(model, data)
    gripper = forward_kinematics(sensed["joint_angles"])
    held = sensed["grip_force"] > HOLDING_FORCE
    numbers = state_now(gripper, sensed["finger_positions"].sum(), held, gripper[:3, 3])[GRIPPER]
    points = points[np.arange(SHOWN) % len(points)]  # with too few, some count twice, which changes nothing
    return (points - gripper[:3, 3]) @ gripper[:3, :3], numbers


def controls_for(model, data, action) -> np.ndarray:
    """(8,) The joint angles and finger position that do `action`, as near as the arm can get in one step."""
    joints = body_readings(model, data)["joint_angles"]
    change = make_transform(vector_to_rotation(action[3:6]), action[:3])
    target = forward_kinematics(joints) @ change  # from where the gripper is now, moved and turned a little
    return np.append(closest_ik(target, joints, MAX_JOINT_SPEED * STEP), FINGER_CLOSED if action[6] > 0.5 else FINGER_OPEN)


class PickupEnv:
    def __init__(self, seed: int = 0, cameras: bool = False, kinds: tuple[str, ...] | None = None):
        """`kinds` are the objects to draw from. Without it: half made-up shapes, half scans to practice with."""
        self.rng, self.seed = np.random.default_rng(seed), seed
        self.cameras, self.kinds = cameras, kinds
        self.finder = None

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        """A new try. If the object rolls away or cannot be seen, draw again."""
        while not (self._put_object() and self._put_robot() and self._sees_it()):
            pass
        self.steps = self.steps_up = 0
        self.success = self.closing = False
        self.object_seen = np.zeros(3)
        self.progress = self.measure_progress()
        return self.observe()

    # How a try starts

    def _choose(self) -> Thing:
        kind = str(self.rng.choice(self.kinds or (MADE_UP if self.rng.random() < 0.5 else seen_kinds())))
        return made_up(kind, self.rng) if kind in MADE_UP else scanned(kind, self.rng)

    def _put_object(self) -> bool:
        """Another object on the table, on any side."""
        self.thing = self._choose()
        self.model = build_model((self.thing.item,))
        self.data = mujoco.MjData(self.model)
        reset(self.model, self.data)

        up = self.rng.choice(self.thing.sides)
        self.fits = self.thing.fits(up)
        axes = np.roll(np.eye(3), up + 1, axis=1)  # axis number `up` points up
        axes = rot_z(self.rng.uniform(0, 2 * np.pi)) @ (axes if self.rng.random() < 0.5 else np.diag([1, -1, -1]) @ axes)
        quaternion = np.zeros(4)
        mujoco.mju_mat2Quat(quaternion, axes.ravel())
        joint = self.data.joint(f"{NAME}_free")
        joint.qpos[:] = [*self.rng.uniform(NEAREST, FARTHEST), self.thing.sizes[up] / 2, *quaternion]
        while self.data.time < SETTLING:
            mujoco.mj_step(self.model, self.data)
        x, y = joint.qpos[:2]
        inside = NEAREST[0] < x < FARTHEST[0] and NEAREST[1] < y < FARTHEST[1]
        return bool(inside and np.abs(joint.qvel).max() < STILL)

    def _put_robot(self) -> bool:
        """The gripper anywhere above the table, open, tilted and turned at random, and not touching anything."""
        towards, tilt = self.rng.uniform(0, 2 * np.pi), self.rng.uniform(0, MOST_TILT)
        turn = rot_z(self.rng.uniform(-np.pi / 2, np.pi / 2))  # the gripper is the same after half a turn
        tilted = vector_to_rotation(tilt * np.array([np.cos(towards), np.sin(towards), 0])) @ turn
        home = forward_kinematics(HOME_ARM_QPOS)[:3, :3]
        joints = solve_ik(make_transform(tilted @ home, self.rng.uniform(LOWEST_START, HIGHEST_START)), HOME_ARM_QPOS)
        if joints is None:
            return False
        for name, angle in zip(ARM_JOINTS, joints, strict=True):
            self.data.joint(name).qpos[0] = angle
        self.data.qvel[:] = 0
        self.data.ctrl[:7] = joints
        mujoco.mj_forward(self.model, self.data)
        robot = self.model.body_rootid[self.model.body("hand").id]
        return not any(robot in self.model.body_rootid[self.model.geom_bodyid[c.geom]] for c in self.data.contact)

    def _sees_it(self) -> bool:
        if self.cameras:
            if self.finder:
                self.finder.renderer.close()
                self.finder.alone_renderer.close()
            self.finder = BoxFinder(self.model, DEPTH_NOISE, self.seed, fixed_camera=True)
        points = self.finder.look(self.data) if self.finder else self._in_view()
        self.last_points = None
        return len(points) >= FEWEST

    # What the robot knows

    def _gripper(self) -> np.ndarray:
        """(4, 4) Where the gripper is, from the joint angles."""
        return forward_kinematics(body_readings(self.model, self.data)["joint_angles"])

    def observe(self) -> tuple[np.ndarray, np.ndarray]:
        if self.finder:
            return from_gripper(self.model, self.data, self.finder.cloud(self.data)[:SHOWN])
        points = self._in_view()
        gripper = self._gripper()
        if len(points) >= FEWEST:
            self.last_points = points
        elif self.grabbed:  # hidden: the last ones it saw, which move with the hand. The same as in BoxFinder.cloud
            self.last_points = (self.last_points - self.last_gripper[:3, 3]) @ self.last_gripper[:3, :3] @ gripper[:3, :3].T + gripper[:3, 3]
        self.last_gripper = gripper
        return from_gripper(self.model, self.data, self.last_points[:SHOWN])

    def _on_object(self) -> np.ndarray:
        """(POINTS, 3) All over the object's surface, in the robot's frame."""
        body = self.data.body(NAME)
        return self.thing.points @ body.xmat.reshape(3, 3).T + body.xpos

    def _in_view(self) -> np.ndarray:
        """(n, 3) Those that the wrist camera or the fixed one can see: in the picture, and with nothing in front."""
        points = self._on_object()
        seen = np.zeros(len(points), bool)
        for name, own_body in (("wrist", self.model.body("hand").id), ("across", -1)):
            camera = self.data.camera(name)
            ways = points - camera.xpos
            x, y, z = (ways @ camera.xmat.reshape(3, 3)).T  # it looks along its own -z
            edge = np.tan(np.radians(self.model.camera(name).fovy[0]) / 2) * -z
            in_picture = (z < 0) & (np.abs(y) < edge) & (np.abs(x) < edge * WIDTH / HEIGHT)
            far = np.linalg.norm(ways, axis=1)
            hit, distance = np.zeros(len(points), np.int32), np.zeros(len(points))
            mujoco.mj_multiRay(
                self.model, self.data, camera.xpos, (ways / far[:, None]).ravel(), DRAWN, 0, own_body, hit, distance, None, len(points), 10.0
            )  # fmt: skip
            seen |= in_picture & ((hit < 0) | (distance > far - HIDES))
        return points[seen & (points[:, 2] > STANDS_OUT)]  # the cameras cannot tell what is lower from the table

    # The reward

    def _squeezed(self) -> bool:
        """Do both fingers touch the object, push on it from opposite sides, and is there room for it in between?"""
        touching = set()
        for contact in self.data.contact:
            bodies = {self.model.body(b).name for b in self.model.geom_bodyid[contact.geom]}
            if NAME in bodies:
                touching |= bodies
        sensed = body_readings(self.model, self.data)
        return touching.issuperset(FINGERS) and sensed["grip_force"] > HOLDING_FORCE and sensed["finger_positions"].sum() > GAP

    def measure_progress(self) -> float:
        """How far along the pickup is. The reward for a step is how much this went up.

        So undoing something costs what doing it earned, and nothing can be earned by repeating it.
        """
        gripper = self._gripper()
        middle = self.data.body(NAME).xipos
        seen, seen_before = (middle - gripper[:3, 3]) @ gripper[:3, :3], self.object_seen
        self.object_seen = seen

        distance = np.linalg.norm(seen)
        self.grabbed = self._squeezed()
        moves_along = np.linalg.norm(seen - seen_before) < SLIP
        height = np.clip(self._on_object()[:, 2].min(), 0, HIGHEST)  # of its lowest point: tipping it over is not lifting
        self.is_up = bool(self.grabbed and height >= HIGHEST)
        return float(-REACH * distance + GRAB * self.grabbed + LIFT * height * (self.grabbed and moves_along))

    def step(self, action) -> tuple[tuple[np.ndarray, np.ndarray], float, bool]:
        """Do one action, which takes STEP seconds. Returns what the robot sees then, the reward, and if the try is over.

        `env.success` says whether it ended because the object was picked up.
        `action` is 7 numbers, along the gripper's own axes: move (3, metres), turn (3, radians), grip (over 0.5 is yes).
        """
        # Go there smoothly: a little further before every tick of the simulator
        start, end = self.data.ctrl.copy(), controls_for(self.model, self.data, action)
        pose = self._gripper()
        ticks = round(STEP / self.model.opt.timestep)
        for tick in range(1, ticks + 1):
            self.data.ctrl[:] = start + tick / ticks * (end - start)
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

        before, self.progress = self.progress, self.measure_progress()
        reward = self.progress - before

        # What it cost to get there
        change = np.linalg.inv(pose) @ self._gripper()
        reward -= MOVING * np.linalg.norm(change[:3, 3]) + TURNING * np.linalg.norm(rotation_to_vector(change[:3, :3]))
        was_closing, self.closing = self.closing, bool(action[6] > 0.5)
        reward -= SWITCHING * (self.closing != was_closing)

        # Over once the object has been held up long enough, or when time runs out
        self.steps += 1
        self.steps_up = self.steps_up + 1 if self.is_up else 0
        self.success = self.steps_up >= round(HOLD / STEP)
        done = self.success or self.steps >= round(TIME_LIMIT / STEP)
        reward += SUCCESS * self.success
        return self.observe(), reward, done
