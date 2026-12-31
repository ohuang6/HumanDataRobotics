"""Put any object anywhere, press Enter, and watch the trained robot try to pick it up. It sees only with its cameras.

    .venv/bin/mjpython scripts/rl/watch.py
    .venv/bin/mjpython scripts/rl/watch.py --policy outputs/rl/pickup_seed0.pt   # the one that only practiced with the cube

The names marked (new) are objects it never practiced with. The cube is one of the made-up shapes.

8 and 9 switch between objects. Double-click the table to put the object there. Or double-click the object, then
hold Ctrl and drag it with the right mouse button. The left and right arrow keys turn it, up and down put it on
another side. Enter starts, Esc or Backspace cancels.
"""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))  # for the demos of the imitation project
from try_any_object import TryObject  # noqa: E402
from try_can import play  # noqa: E402

from hdr.learn.points import SHOWN  # noqa: E402
from hdr.rl.env import DEPTH_NOISE, STEP, TIME_LIMIT, controls_for, from_gripper  # noqa: E402
from hdr.rl.learner import Learner  # noqa: E402
from hdr.rl.network import to_robot  # noqa: E402
from hdr.rl.objects import UNSEEN, WIDEST  # noqa: E402
from hdr.sim.scans import load_scan  # noqa: E402
from hdr.sim.scene import ALL_ITEMS, build_model, reset, scan_item, show_fixed_camera  # noqa: E402
from hdr.vision.depth_box import BoxFinder  # noqa: E402

OTHERS = (
    "rubiks cube", "foam brick", "sugar box", "pudding box", "gelatin box", "potted meat can",
    "tomato soup can", "tuna can", "mustard bottle", "banana", "apple", "lemon", "orange", "strawberry",
    "tennis ball", "golf ball", "marker", "hammer",
)  # fmt: skip
CUBE = next(item for item in ALL_ITEMS if item.name == "cube")


class Driver:
    """Look, act for one step, look again. The same as PickupEnv.step, for a window that runs the simulator itself."""

    def __init__(self, model, data, learner: Learner, finder: BoxFinder):
        self.model, self.learner, self.finder = model, learner, finder
        self.finder.box = None  # forget where the object was in the last try
        self.looked = -np.inf

    def update(self, data) -> None:
        if data.time - self.looked >= STEP - 1e-9:
            mujoco.mj_forward(self.model, data)
            points, gripper = from_gripper(self.model, data, self.finder.cloud(data)[:SHOWN])
            action = self.learner.act(points[None], gripper[None], explore=False)[0]
            self.start, self.end = data.ctrl.copy(), controls_for(self.model, data, to_robot(action))
            self.looked = data.time
        progress = (data.time - self.looked + self.model.opt.timestep) / STEP
        data.ctrl[:] = self.start + min(progress, 1.0) * (self.end - self.start)


class Watch(TryObject):
    time_limit = TIME_LIMIT

    def text(self) -> tuple[str, str]:
        left, right = super().text()
        return left, right.replace(f"{self.name},", f"{self.name} (new),") if self.name in UNSEEN else right


def make_scene():
    """The scene with every object in it, and (name, sizes, which side is up) of each. The cube comes first."""
    cube = replace(CUBE, shapes=(replace(CUBE.shapes[0], z=0.0),))  # its origin in its middle, like the scans
    kinds, items = [("cube", np.full(3, 2 * CUBE.shapes[0].size[0]), 2)], [cube]
    for name in OTHERS:
        sizes = load_scan(scan_item(name).scan)[2]
        # Lying as flat as it can while the open fingers still fit around it from above
        up = next(side for side in (2, 1, 0) if np.delete(sizes, side).min() < WIDEST)
        kinds.append((name, sizes, up))
        items.append(scan_item(name, name.replace(" ", "_")))
    # Far apart until one is put on the table
    model = build_model(tuple(replace(item, xy=(5.0 + i, 5.0)) for i, item in enumerate(items)))
    # The cameras cannot see things closer than a fixed share of the scene's size. The objects waiting far away make it
    # larger, and then the cube vanishes just before the grip. So keep the size it has without them
    model.stat.extent = build_model((CUBE,)).stat.extent
    data = mujoco.MjData(model)
    reset(model, data)
    return model, data, kinds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", type=Path, default=Path("outputs/rl/pickup.pt"))
    parser.add_argument("--seconds", type=float, default=float("inf"), help="close automatically after this long")
    args = parser.parse_args()

    learner = Learner("cpu")
    learner.load(args.policy)
    model, data, kinds = make_scene()
    finder = BoxFinder(model, DEPTH_NOISE, fixed_camera=True)
    show_fixed_camera(model)

    def game(viewer, keys):
        return Watch(model, data, viewer, keys, lambda data: Driver(model, data, learner, finder), kinds, "wrist + fixed depth cameras")

    play(model, data, game, args.seconds, look_at=(0.55, 0.1, 0.2), distance=2.4)


if __name__ == "__main__":
    main()
