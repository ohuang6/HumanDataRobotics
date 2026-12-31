"""Put any object anywhere, press Enter, and watch the robot look at it and pick it up.

    .venv/bin/mjpython scripts/try_any_object.py         # the policy sees the object's points and decides when to grip
    .venv/bin/mjpython scripts/try_any_object.py --box   # the older policy, which sees a box around it instead
    .venv/bin/mjpython scripts/try_any_object.py --box --exact   # cheating, for debugging: the simulator says where it is

The objects are 3D scans of the ones in the human videos. 8 and 9 switch between them.
Double-click the table to put the object there. Or double-click the object, then hold Ctrl and drag
it with the right mouse button. The left and right arrow keys turn it, up and down put it on another side.
Enter sends the robot home. It looks at the object with its wrist
depth camera and a fixed one across the table (both orange), moves to where a person's
hand would start for a box of that size, and the policy takes over. It looks again before every move.
Esc or Backspace cancels the run.
"""

import argparse
from dataclasses import replace

import mujoco
import numpy as np
import torch
from try_can import DOWN, LEFT, RIGHT, UP, TryCan, play

from hdr.learn.any_object import BoxHeld, Start, get_ready, load_weights
from hdr.learn.points import PointPolicy
from hdr.sim.scans import load_scan
from hdr.sim.scene import build_model, find_data, reset, scan_item, show_fixed_camera

PREVIOUS, NEXT = ord("8"), ord("9")
AWAY = -3.0  # metres; under the floor
SIDE_UP = ("longest", "middle", "shortest")


class TryObject(TryCan):
    """`kinds` is a list of (kind of object, sizes with the longest first, which side the person found facing up)."""

    def __init__(self, model, data, viewer, keys, start_policy, kinds, found_by: str = "the robot's own depth sensor"):
        self.kinds = kinds
        of_body = [np.flatnonzero(model.geom_bodyid == model.body(_body(kind)).id) for kind, *_ in kinds]
        self.geoms = [geoms[model.geom_contype[geoms] > 0] for geoms in of_body]  # those that can be touched
        self._choose(model, data, 0)
        super().__init__(model, data, viewer, keys, start_policy, found_by, item=_body(self.name))

    def _choose(self, model, data, which: int) -> None:
        """Every object is in the scene, but all except this one are out of sight and cannot be touched."""
        self.which = which % len(self.kinds)
        self.name, self.sizes, self.up = self.kinds[self.which]
        for i, ((kind, *_), geoms) in enumerate(zip(self.kinds, self.geoms, strict=True)):
            model.geom_contype[geoms] = model.geom_conaffinity[geoms] = i == self.which
            model.body_gravcomp[model.body(_body(kind)).id] = i != self.which
        self.can_id, self.joint = model.body(_body(self.name)).id, data.joint(f"{_body(self.name)}_free")

    def _put_can(self) -> None:
        """Rest the box on the table at `xy`, on the chosen side, turned by `yaw`."""
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        for kind, *_ in self.kinds:  # put the others away
            self.data.joint(f"{_body(kind)}_free").qpos[:3] = [0, 0, AWAY]
            self.data.joint(f"{_body(kind)}_free").qvel[:] = 0
        rotation = np.zeros((3, 3))
        rotation[:, self.up] = [0, 0, 1]
        rotation[:, (self.up + 1) % 3] = [c, s, 0]
        rotation[:, (self.up + 2) % 3] = [-s, c, 0]
        quaternion = np.zeros(4)
        mujoco.mju_mat2Quat(quaternion, rotation.ravel())
        self.joint.qpos[:] = [*self.xy, self.sizes[self.up] / 2, *quaternion]
        self.joint.qvel[:] = 0
        mujoco.mj_forward(self.model, self.data)

    def _press(self, key: int) -> None:
        if key in (PREVIOUS, NEXT):
            self._choose(self.model, self.data, self.which + (1 if key == NEXT else -1))
            self._set_up("Ready")
        elif key in (UP, DOWN):
            self.up = (self.up + (1 if key == DOWN else -1)) % 3
            self._set_up("Ready")
        else:
            super()._press(key)

    def _held_check(self):
        return BoxHeld(self.model, self.data, self.sizes, _body(self.name))

    def _describe(self) -> str:
        return f"{self.name}, {SIDE_UP[self.up]} side up, turned {np.degrees(self.yaw) % 180:.0f} degrees"

    def text(self) -> tuple[str, str]:
        rows = [
            ("8 / 9", "previous / next object"),
            ("Double-click table", "put the object there"),
            ("Double-click object, Ctrl + right-drag", "drag it"),
            ("Left / Right arrow", "turn it"),
            ("Up / Down arrow", "put it on another side"),
            ("Enter", "robot goes home, gets ready and starts"),
            ("Esc or Backspace", "cancel and reset"),
            ("", ""),
            ("Object", f"{self.name}, {' x '.join(f'{100 * s:.0f}' for s in self.sizes)} cm"),
            ("Seen by", self.found_by),
            ("Status", self.status),
            ("Score", f"{self.wins} of {self.tries}"),
        ]
        return tuple("\n".join(column) for column in zip(*rows, strict=True))


def _body(kind: str) -> str:
    return kind.replace(" ", "_")


def kinds_from(saved) -> list[tuple[str, np.ndarray, int]]:
    """Every kind of object the policy learned from, lying as in the first pickup the robot could copy."""
    kinds = {}
    for name, pose, _ in saved["boxes"]:
        if name not in kinds:
            kinds[name] = (name, load_scan(scan_item(name).scan)[2], int(np.abs(pose.numpy()[2, :3]).argmax()))
    return [kinds[name] for name in sorted(kinds)]


def policy_starter(model, saved, kinds, exact: bool = False):
    policy = load_weights(saved["weights"])
    pairs = zip(saved["starts"].numpy(), saved["sizes"].numpy(), strict=True)
    starts = [Start(gripper, box, sizes) for (gripper, box), sizes in pairs]
    finder = None
    if not exact:
        from hdr.vision.depth_box import BoxFinder

        # The older policy was only ever tested with the wrist camera
        fixed_camera = isinstance(policy, PointPolicy)
        finder = BoxFinder(model, depth_noise=0.01, fixed_camera=fixed_camera)
        if fixed_camera:
            show_fixed_camera(model)

    def told(data):
        """The simulator's answer, for whichever object is on the table."""
        name, sizes, _ = next(kind for kind in kinds if data.body(_body(kind[0])).xpos[2] > AWAY / 2)
        body = data.body(_body(name))
        axes = body.xmat.reshape(3, 3)
        return body.xpos.copy(), axes[:, 0].copy(), axes[:, 2].copy(), sizes

    def start(data):
        if finder:  # forget the last run
            finder.box = None
        return get_ready(model, data, policy, finder or told, starts)

    return start


def make_scene(kinds):
    # Far apart until one is put on the table
    model = build_model(tuple(replace(scan_item(kind, _body(kind)), xy=(5.0 + i, 5.0)) for i, (kind, *_) in enumerate(kinds)))
    data = mujoco.MjData(model)
    reset(model, data)
    return model, data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exact", action="store_true", help="cheat: the simulator tells the robot where the object is")
    parser.add_argument("--box", action="store_true", help="use the older policy, which sees a box around the object")
    parser.add_argument("--seconds", type=float, default=float("inf"), help="close automatically after this long")
    args = parser.parse_args()

    if args.exact and not args.box:
        parser.error("--exact needs --box: only the older policy can be told where the object is")

    saved = torch.load(find_data(f"policies/{'all_objects' if args.box else 'points'}.pt"), map_location="cpu", weights_only=True)
    kinds = kinds_from(saved)
    model, data = make_scene(kinds)
    start_policy = policy_starter(model, saved, kinds, args.exact)
    found_by = "the simulator (cheating)" if args.exact else "wrist depth camera" if args.box else "wrist + fixed depth cameras"
    view = {} if args.box else {"look_at": (0.55, 0.1, 0.2), "distance": 2.4}  # far enough back to see the fixed camera
    play(model, data, lambda viewer, keys: TryObject(model, data, viewer, keys, start_policy, kinds, found_by), args.seconds, **view)
