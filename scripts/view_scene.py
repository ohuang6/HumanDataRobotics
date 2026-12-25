"""Open the scene in an interactive window, with a live readout of the gripper.

macOS needs MuJoCo's own launcher:  .venv/bin/mjpython scripts/view_scene.py
With --click, double-click a point and the gripper moves there.
With --pickup, the scripted expert picks up the ball again and again, from random places.
With --policy, you place the ball and the trained policy picks it up, using only the wrist camera.
With --forces, graph the forces on the gripper.
"""

import argparse
import time
from collections import deque

import mujoco
import mujoco.viewer
import numpy as np

from hdr.data.demos import IMAGE_HEIGHT, IMAGE_WIDTH
from hdr.kinematics.panda import forward_kinematics
from hdr.learn.controller import HeldCheck, PolicyController, load_policy
from hdr.motion.pickup import BALL_AREA, PickupExpert, ball_is_lifted, ball_position, place_ball, random_ball_xy
from hdr.motion.reach import CONTROL_PERIOD, command_at, plan_reach
from hdr.sim.force_graph import ForceGraph
from hdr.sim.scene import ARM_JOINTS, FINGER_JOINTS, REPO_ROOT, TABLE_CENTER_X, TABLE_SIZE, build_model, reset

ROBOT_BODIES = {f"link{i}" for i in range(8)} | {"hand", "left_finger", "right_finger"}
READOUT_PERIOD = 0.1  # seconds between readout updates
GRAPH_PERIOD = 0.05  # seconds between graph redraws
FRAME_PERIOD = 1 / 60  # seconds between window updates
ENTER_KEYS = {257, 335}  # main keyboard and number pad
MAX_LAG = 0.2  # seconds the simulation may trail real time before we stop catching up


def gripper_readout(data: mujoco.MjData) -> tuple[str, str, str]:
    """Labels and values for the on-screen box, and a one-line version for the terminal.

    The pose comes from our own matrix chain, fed with the arm's current joint angles.
    """
    q = np.array([data.joint(name).qpos[0] for name in ARM_JOINTS])
    opening = sum(data.joint(name).qpos[0] for name in FINGER_JOINTS)
    T = forward_kinematics(q) + 0.0  # + 0.0 turns -0.0 into 0.0

    def fmt(values, spec):
        return " ".join(format(v, spec) for v in values)

    x, y, z = T[:3, 3]
    rows = [
        ("GRIPPER (tcp)", ""),
        ("x forward", f"{x:+.3f} m"),
        ("y left", f"{y:+.3f} m"),
        ("z up", f"{z:+.3f} m"),
        ("reaches along", fmt(T[:3, 2], "+.2f")),
        ("jaws open along", fmt(T[:3, 1], "+.2f")),
        ("jaw opening", f"{opening * 100:.1f} cm"),
        ("", ""),
        ("T base->tcp", fmt(T[0], "+.2f")),
        *[("", fmt(row, "+.2f")) for row in T[1:]],
        ("", ""),
        *[(f"joint {i}", f"{angle:+.1f} deg") for i, angle in enumerate(np.degrees(q), start=1)],
    ]
    labels, values = ("\n".join(column) for column in zip(*rows, strict=True))
    line = f"x {x:+.3f}  y {y:+.3f}  z {z:+.3f} m | open {opening * 100:4.1f} cm | joints {fmt(np.degrees(q), '+6.1f')} deg"
    return labels, values, line


class DoubleClicks:
    """Notices double-clicks. The viewer stores one as a body plus a point in that body's frame."""

    def __init__(self, data, viewer):
        self.data, self.viewer = data, viewer
        self.last = self._stored()

    def _stored(self) -> tuple:
        return self.viewer.perturb.select, *self.viewer.perturb.localpos

    def poll(self) -> tuple[str, np.ndarray] | None:
        """Name of the body and the point clicked in the base frame, or None if nothing is new."""
        stored = self._stored()
        if stored == self.last:
            return None
        self.last = stored
        body = self.data.body(stored[0])
        return body.name, body.xpos + body.xmat.reshape(3, 3) @ np.array(stored[1:]) + 0.0


class ClickToMove:
    """Feeds the arm the joint commands that take it to each double-clicked point."""

    def __init__(self, model, data, viewer):
        self.model, self.data, self.viewer = model, data, viewer
        self.clicks = DoubleClicks(data, viewer)
        self.path = None
        self.start_time = 0.0

    def update(self) -> None:
        """Call once per simulation step."""
        if click := self.clicks.poll():
            self._go_to(*click)
        if self.path is not None:
            elapsed = self.data.time - self.start_time
            self.data.ctrl[:7] = command_at(self.path, elapsed)
            if elapsed >= (len(self.path) - 1) * CONTROL_PERIOD:
                self.path = None  # done; the sliders work again

    def _go_to(self, body_name: str, point: np.ndarray) -> None:
        where = "({:.3f}, {:.3f}, {:.3f})".format(*point)
        if body_name in ROBOT_BODIES:
            print("\nThat is the robot itself. Double-click the table or an item.")
            return
        path = plan_reach(self.data.ctrl[:7], point) if point[2] > -0.005 else None
        self._mark(point, reachable=path is not None)
        if path is None:
            print(f"\n{where} is out of reach")
            return
        print(f"\nMoving to {where}")
        self.path, self.start_time = path, self.data.time

    def _mark(self, point: np.ndarray, reachable: bool) -> None:
        """Dot on the clicked point: pink if the arm is going there, dark if it cannot."""
        color = [1, 0, 0.8, 1] if reachable else [0.15, 0.15, 0.15, 1]
        scene = self.viewer.user_scn
        mujoco.mjv_initGeom(
            scene.geoms[0], mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, 0.008), point, np.eye(3).ravel(), np.array(color)
        )
        scene.ngeom = 1


class RepeatExpert:
    """Runs the scripted expert over and over, with the ball somewhere new each time."""

    def __init__(self, model, data):
        self.model, self.data = model, data
        self.rng = np.random.default_rng()
        self._start()

    def _start(self) -> None:
        set_up_pickup(self.model, self.data, random_ball_xy(self.rng))
        self.expert = PickupExpert(self.data)
        self.last_time = self.data.time

    def update(self) -> None:
        """Call once per simulation step."""
        if self.data.time < self.last_time:  # the scene was reset from the viewer
            self._start()
        self.last_time = self.data.time
        self.expert.update(self.data)
        if self.expert.phase == "done":
            print("\nPicked up" if ball_is_lifted(self.data) else "\nMissed")
            self._start()


class TryPolicy:
    """You place the ball, press Enter, and the trained policy tries to pick it up."""

    TIME_LIMIT = 10.0

    def __init__(self, model, data, viewer, keys: deque, make_driver):
        self.model, self.data, self.keys, self.make_driver = model, data, keys, make_driver
        self.clicks = DoubleClicks(data, viewer)
        self.wins = self.tries = 0
        self._outline_training_area(viewer.user_scn)
        self._wait_with_ball_at(ball_position(data)[:2])

    def _wait_with_ball_at(self, xy) -> None:
        set_up_pickup(self.model, self.data, xy)
        self.ball_xy, self.last_time = np.array(xy), self.data.time
        self.driver, self.finished = None, False
        inside = all(low <= v <= high for v, (low, high) in zip(xy, BALL_AREA, strict=True))
        self.status = "Ready" if inside else "Ready (outside the trained area)"

    def _start(self) -> None:
        if self.finished:  # same ball position again
            self._wait_with_ball_at(self.ball_xy)
        self.ball_xy = ball_position(self.data)[:2]
        self.driver, self.held, self.started = self.make_driver(self.data), HeldCheck(), self.data.time
        self.status = "Running"

    def _finish(self, success: bool) -> None:
        self.driver, self.finished = None, True
        self.tries += 1
        self.wins += success
        self.status = "Picked up!" if success else "Missed"
        x, y = self.ball_xy
        print(f"\n{self.status} Ball at ({x:.2f}, {y:+.2f}). Score: {self.wins} of {self.tries}")

    def _place(self, body_name: str, point: np.ndarray) -> None:
        x, y, z = point
        half_length, half_width = TABLE_SIZE[:2] / 2 - 0.04
        on_table = abs(z) < 0.005 and abs(x - TABLE_CENTER_X) < half_length and abs(y) < half_width
        if body_name != "world" or not on_table or np.hypot(x, y) < 0.2:
            print("\nDouble-click an empty spot on the table, away from the robot's base.")
            return
        self._wait_with_ball_at((x, y))

    def update(self) -> None:
        """Call once per simulation step."""
        if self.data.time < self.last_time:  # the scene was reset from the viewer
            self._wait_with_ball_at(self.ball_xy)
        self.last_time = self.data.time
        if click := self.clicks.poll():
            self._place(*click)
        if ENTER_KEYS & {self.keys.popleft() for _ in range(len(self.keys))} and self.driver is None:
            self._start()
        if self.driver is not None:
            self.driver.update(self.data)
            success = self.held.update(self.data)
            if success or self.data.time - self.started > self.TIME_LIMIT:
                self._finish(success)

    def help_text(self) -> tuple[str, str]:
        rows = [
            ("Double-click table", "move the ball"),
            ("Enter", "start"),
            ("Green outline", "trained area"),
            ("", ""),
            ("Status", self.status),
            ("Score", f"{self.wins} of {self.tries}"),
        ]
        return tuple("\n".join(column) for column in zip(*rows, strict=True))

    @staticmethod
    def _outline_training_area(scene) -> None:
        """Drawn only in this window. The robot's cameras do not see it."""
        (x0, x1), (y0, y1) = BALL_AREA
        corners = [np.array([x, y, 0.001]) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
        for i, geom in enumerate(scene.geoms[:4]):
            capsule = mujoco.mjtGeom.mjGEOM_CAPSULE
            mujoco.mjv_initGeom(geom, capsule, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array([0.2, 0.9, 0.3, 1]))
            mujoco.mjv_connector(geom, capsule, 0.002, corners[i], corners[(i + 1) % 4])
        scene.ngeom = 4


def set_up_pickup(model, data, ball_xy) -> None:
    """Arm at home, ball in place. The clock keeps running, or the viewer would rush to catch up."""
    now = data.time
    reset(model, data)
    data.time = now
    place_ball(model, data, ball_xy)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--seconds", type=float, default=float("inf"), help="close automatically after this long")
parser.add_argument("--frames", action="store_true", help="draw each body's axes: x red, y green, z blue")
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--click", action="store_true", help="double-click a point to send the gripper there")
mode.add_argument("--pickup", action="store_true", help="watch the scripted expert pick up the ball")
mode.add_argument("--policy", action="store_true", help="place the ball yourself and let the trained policy try")
parser.add_argument("--forces", action="store_true", help="graph the forces on the gripper")
args = parser.parse_args()

model = build_model()
data = mujoco.MjData(model)
reset(model, data)

keys = deque()  # filled from the window's own thread
with mujoco.viewer.launch_passive(model, data, key_callback=keys.append) as viewer:
    viewer.cam.lookat[:] = [0.35, 0, 0.2]
    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.9, 140, -25
    if args.frames:
        viewer.opt.frame = mujoco.mjtFrame.mjFRAME_BODY
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = True
    controller = None
    if args.click:
        controller = ClickToMove(model, data, viewer)
    elif args.pickup:
        controller = RepeatExpert(model, data)
    elif args.policy:
        policy, horizon = load_policy(REPO_ROOT / "data/policies/bc_v1.pt")
        renderer = mujoco.Renderer(model, height=IMAGE_HEIGHT, width=IMAGE_WIDTH)
        controller = TryPolicy(
            model, data, viewer, keys, lambda data: PolicyController(model, data, renderer, policy, horizon)
        )
    force_graph = ForceGraph(model, data) if args.forces else None
    next_readout = next_graph = 0.0
    start = time.time()
    clock_offset = start - data.time  # real time minus simulated time

    while viewer.is_running() and time.time() - start < args.seconds:
        frame_start = time.time()
        if abs(frame_start - clock_offset - data.time) > MAX_LAG:
            clock_offset = frame_start - data.time  # fell behind or was reset: carry on from here
        while data.time < frame_start - clock_offset:
            if controller:
                controller.update()
            mujoco.mj_step(model, data)
            if force_graph:
                force_graph.record()

        if frame_start >= next_readout:
            labels, values, line = gripper_readout(data)
            texts = [(None, mujoco.mjtGridPos.mjGRID_TOPRIGHT, labels, values)]
            if isinstance(controller, TryPolicy):
                texts.append((None, mujoco.mjtGridPos.mjGRID_TOPLEFT, *controller.help_text()))
            viewer.set_texts(texts)
            print(f"\r{line}", end="", flush=True)
            next_readout = frame_start + READOUT_PERIOD
        if force_graph and frame_start >= next_graph and viewer.viewport is not None:
            viewer.set_figures(force_graph.figures(viewer.viewport))
            next_graph = frame_start + GRAPH_PERIOD
        viewer.sync()
        time.sleep(max(0, FRAME_PERIOD - (time.time() - frame_start)))
print()
