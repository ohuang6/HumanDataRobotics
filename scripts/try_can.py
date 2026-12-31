"""Put the can anywhere, press Enter, and watch the policy learned from human video try to pick it up.

    .venv/bin/mjpython scripts/try_can.py           # the robot finds the can with its own camera and depth
    .venv/bin/mjpython scripts/try_can.py --exact   # cheating, for debugging: the simulator says where it is

The robot pauses briefly for each look, because finding the can takes about a third of a second.

Double-click the table to put the can there. Or double-click the can, then hold Ctrl and drag it with
the right mouse button. The arrow keys turn it and lay it down. Enter sends the robot home. It looks at the can, moves to where a person's hand would start, and the policy takes over.
Esc or Backspace cancels the run: robot home, can back where you put it, nothing added to the score.
"""

import argparse
import time
from collections import deque
from dataclasses import replace

import mujoco
import mujoco.viewer
import numpy as np
import torch

from hdr.learn.can import TIME_LIMIT, CanHeld
from hdr.learn.get_ready import ReadyController
from hdr.learn.state import StatePolicy
from hdr.sim.scene import ALL_ITEMS, TABLE_CENTER_X, TABLE_SIZE, build_model, find_data, reset

ENTER, CANCEL, RIGHT, LEFT, DOWN, UP = {257, 335}, {256, 259}, 262, 263, 264, 265  # key codes
TURN = np.radians(15)  # per key press
NEAREST_BASE = 0.25  # metres; the can may not be put closer to the robot's base
FRAME_PERIOD = 1 / 60  # seconds between window updates
MAX_LAG = 0.2  # seconds the simulation may trail real time before we stop catching up


class TryCan:
    """`start_policy(data)` returns something that drives the robot when its `update(data)` is called."""

    time_limit = TIME_LIMIT

    def __init__(self, model, data, viewer, keys: deque, start_policy, found_by: str = "the robot's own sensors", item: str = "can"):
        self.found_by = found_by
        self.model, self.data, self.viewer, self.keys, self.start_policy = model, data, viewer, keys, start_policy
        self.radius, self.half = model.geom(f"{item}_0").size[:2]
        self.can_id, self.joint = model.body(item).id, data.joint(f"{item}_free")
        self.xy, self.yaw, self.lying = np.array([0.5, 0.0]), 0.0, False
        self.driver = self.drag = None
        self.wins = self.tries = 0
        self.last_click = self._click()
        self._set_up("Ready")

    # Placing the can

    def _put_can(self) -> None:
        """Rest the can on the table at `xy`, standing, or lying and pointing along `yaw`."""
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        axis = np.array([c, s, 0.0]) if self.lying else np.array([0.0, 0, 1])
        x = np.array([0.0, 0, -1]) if self.lying else np.array([c, s, 0.0])
        rotation = np.column_stack([x, np.cross(axis, x), axis])
        quaternion = np.zeros(4)
        mujoco.mju_mat2Quat(quaternion, rotation.ravel())
        centre = np.array([*self.xy, self.radius if self.lying else self.half])
        self.joint.qpos[:] = [*(centre - axis * self.half), *quaternion]  # the can's origin is its base
        self.joint.qvel[:] = 0
        mujoco.mj_forward(self.model, self.data)

    def _set_up(self, status: str) -> None:
        """Robot at home, can on the table. The clock keeps running, or the window would rush to catch up."""
        now = self.data.time
        reset(self.model, self.data)
        self.data.time = self.last_time = now
        self._put_can()
        self.driver, self.moved_since_run, self.status = None, True, status

    def _move_to(self, xy) -> None:
        half_length, half_width = TABLE_SIZE[:2] / 2 - 0.06
        x = np.clip(xy[0], TABLE_CENTER_X - half_length, TABLE_CENTER_X + half_length)
        y = np.clip(xy[1], -half_width, half_width)
        if np.hypot(x, y) >= NEAREST_BASE:
            self.xy = np.array([x, y])

    def _click(self) -> tuple:
        return self.viewer.perturb.select, *self.viewer.perturb.localpos

    def _follow_mouse(self) -> None:
        """Double-click to jump there, or drag. The can slides on the table instead of being pulled by a force."""
        mouse = self.viewer.perturb
        if (click := self._click()) != self.last_click:
            self.last_click = click
            point = np.array(click[1:])
            if click[0] == 0 and abs(point[2]) < 0.005:  # the table
                self._move_to(point[:2])
                self._set_up("Ready")
        if not mouse.active or mouse.select != self.can_id:
            self.drag = None
            return
        if self.drag is None:  # a new drag: remember where everything was
            if not self.moved_since_run:
                self._set_up("Ready")
            self.drag = mouse.refpos.copy(), self._turn_of(mouse.refquat), self.xy.copy(), self.yaw
        start, start_turn, xy, yaw = self.drag
        moved = mouse.refpos - start
        # Dragging up the screen lifts things in this viewer. Take it as pushing the can away instead
        away = np.radians(self.viewer.cam.azimuth)
        self._move_to(xy + moved[:2] + moved[2] * np.array([np.cos(away), np.sin(away)]))
        self.yaw = yaw + self._turn_of(mouse.refquat) - start_turn
        self.data.xfrc_applied[self.can_id] = 0
        self._put_can()

    @staticmethod
    def _turn_of(quaternion) -> float:
        w, x, y, z = quaternion
        return float(2 * np.arctan2(z, w))

    # Running the policy

    def _press(self, key: int) -> None:
        if key in ENTER:
            self._set_up("Running")
            self.driver, self.held, self.started = self.start_policy(self.data), self._held_check(), self.data.time
            self.moved_since_run = False
        elif key in CANCEL:
            self._set_up("Ready" if self.driver is None else "Cancelled")
        elif key in (LEFT, RIGHT, UP, DOWN):
            self.yaw += {LEFT: TURN, RIGHT: -TURN}.get(key, 0.0)
            self.lying = {DOWN: True, UP: False}.get(key, self.lying)
            self._set_up("Ready")

    # What differs for other objects; see try_any_object.py

    def _held_check(self):
        return CanHeld(self.model, self.data)

    def _describe(self) -> str:
        return f"Can lying at {np.degrees(self.yaw) % 180:.0f} degrees" if self.lying else "Can standing"

    def _finish(self, success: bool, status: str) -> None:
        self.driver, self.status = None, status
        self.tries += 1
        self.wins += success
        print(f"{status}  {self._describe()} at ({self.xy[0]:.2f}, {self.xy[1]:+.2f}). Score: {self.wins} of {self.tries}", flush=True)

    def update(self) -> None:
        """Call once per simulation step."""
        if self.data.time < self.last_time:  # the scene was reset from the viewer
            self._set_up("Ready")
        self.last_time = self.data.time
        while self.keys:
            self._press(self.keys.popleft())
        if self.driver is None:
            self._follow_mouse()
            return
        try:
            self.driver.update(self.data)
        except ValueError:  # it found nothing in the first picture
            self._finish(False, "Cannot see it from home.")
            return
        if self.held.update(self.data):
            self._finish(True, "Picked up, but knocked it first." if self.held.knocked else "Picked up!")
        elif self.data.time - self.started > self.time_limit:
            self._finish(False, "Missed.")

    def text(self) -> tuple[str, str]:
        rows = [
            ("Double-click table", "put the can there"),
            ("Double-click can, Ctrl + right-drag", "drag the can"),
            ("Left / Right arrow", "turn the can"),
            ("Down / Up arrow", "lay it down / stand it up"),
            ("Enter", "robot goes home, gets ready and starts"),
            ("Esc or Backspace", "cancel and reset"),
            ("", ""),
            ("Can found by", self.found_by),
            ("Status", self.status),
            ("Score", f"{self.wins} of {self.tries}"),
        ]
        return tuple("\n".join(column) for column in zip(*rows, strict=True))


def policy_starter(model, path, exact: bool = False):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    policy = StatePolicy()
    policy.load_state_dict(saved["weights"])
    policy.eval()
    finder = None
    if not exact:
        from hdr.vision.live import CanFinder  # slow to load, so only when needed
        from hdr.vision.object_masks import LiveMask

        radius, half = model.geom("can_0").size[:2]
        finder = CanFinder(model, radius, 2 * half, None, depth_noise=0.01)

    def start(data):
        def told(data):
            can = data.geom("can_0")
            return can.xpos.copy(), can.xmat.reshape(3, 3)[:, 2].copy()

        if finder:  # forget the last run
            finder.base_from_can, finder.find_mask = None, LiveMask("a tomato soup can")
        return ReadyController(model, data, policy, saved["horizon"], finder or told, saved["starts"].numpy())

    return start


def make_scene():
    can = next(item for item in ALL_ITEMS if item.name == "can")
    model = build_model((replace(can, xy=(0.5, 0.0)),))
    data = mujoco.MjData(model)
    reset(model, data)
    return model, data


def play(model, data, make_game, seconds: float, look_at=(0.4, 0, 0.15), distance: float = 1.7) -> None:
    """Open the window. `make_game(viewer, keys)` returns what runs in it."""
    keys = deque()  # filled from the window's own thread
    with mujoco.viewer.launch_passive(model, data, key_callback=keys.append) as viewer:
        viewer.cam.lookat[:] = look_at
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = distance, 140, -28
        game, opened = make_game(viewer, keys), time.time()
        clock_offset = opened - data.time  # real time minus simulated time
        while viewer.is_running() and time.time() - opened < seconds:
            frame_start = time.time()
            if abs(frame_start - clock_offset - data.time) > MAX_LAG:
                clock_offset = frame_start - data.time  # fell behind: carry on from here
            while data.time < frame_start - clock_offset:
                game.update()
                mujoco.mj_step(model, data)
            viewer.set_texts([(None, mujoco.mjtGridPos.mjGRID_TOPLEFT, *game.text())])
            viewer.sync()
            time.sleep(max(0, FRAME_PERIOD - (time.time() - frame_start)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exact", action="store_true", help="cheat: the simulator tells the robot where the can is")
    parser.add_argument("--policy", default=find_data("policies/can.pt"))
    parser.add_argument("--seconds", type=float, default=float("inf"), help="close automatically after this long")
    args = parser.parse_args()

    model, data = make_scene()
    start_policy = policy_starter(model, args.policy, args.exact)
    found_by = "the simulator (cheating)" if args.exact else "the robot's own sensors"
    play(model, data, lambda viewer, keys: TryCan(model, data, viewer, keys, start_policy, found_by), args.seconds)
