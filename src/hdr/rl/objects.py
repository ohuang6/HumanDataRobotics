"""The objects the robot practices with: made-up shapes, and 3D scans of real ones.

An object's origin is its middle, and its `sizes` are its lengths along its own x, y and z.
"""

from dataclasses import dataclass
from functools import cache

import mujoco
import numpy as np

from hdr.sim.scans import HOLLOW, MORE_SCANS, SCANS, load_scan
from hdr.sim.scene import FINGER_OPEN, Item, Shape, scan_item

NAME = "object"  # what it is called in the simulator
SMALLEST, LARGEST = 0.02, 0.20  # metres, along each side of a made-up shape
LIGHTEST, HEAVIEST = 0.02, 0.7  # kg, of a made-up shape
ROOM = 0.005  # metres to spare between the open fingers
WIDEST = 2 * FINGER_OPEN - ROOM
MADE_UP = ("box", "cylinder", "ball", "flat box")
THICKEST = 0.06  # metres, of a flat box
EVEN = 0.004  # metres between a scan's points, as in depth_box.py
POINTS = 512  # on the whole surface; the cameras see some of them

# Never practiced with, so they can test if it learned to pick up things in general
UNSEEN = (
    "apple", "banana", "gelatin box", "hammer", "lemon",
    "marker", "mustard bottle", "rubiks cube", "sugar box", "tomato soup can",
)  # fmt: skip


@dataclass(frozen=True)
class Thing:
    kind: str
    item: Item
    sizes: np.ndarray  # (3,)
    points: np.ndarray  # (POINTS, 3) spread evenly over its surface, in random order

    @property
    def sides(self) -> list[int]:
        """The axes that may point up. A flat box always lies flat."""
        return [int(self.sizes.argmin())] if self.kind == "flat box" else [0, 1, 2]

    def fits(self, up: int) -> bool:
        """Do the open fingers fit around it from above, with this axis pointing up?"""
        return bool(np.delete(self.sizes, up).min() < WIDEST)


@cache
def seen_kinds() -> tuple[str, ...]:
    """The scanned objects to practice with: solid, and narrow enough to grip."""
    solid = [kind for kind in (*SCANS, *MORE_SCANS) if kind not in HOLLOW and kind not in UNSEEN]
    return tuple(kind for kind in solid if load_scan(scan_item(kind).scan)[2].min() < WIDEST)


def scanned(kind: str, rng: np.random.Generator) -> Thing:
    item = scan_item(kind, NAME)
    points, box, sizes = load_scan(item.scan)
    points = (points - box[:3, 3]) @ box[:3, :3]
    points = points[rng.permutation(len(points))]
    points = points[np.unique(np.floor(points / EVEN).astype(int), axis=0, return_index=True)[1]]
    return Thing(kind, item, sizes, points[rng.choice(len(points), POINTS, replace=len(points) < POINTS)])


def made_up(kind: str, rng: np.random.Generator) -> Thing:
    """One of MADE_UP, of random size and weight. All fit between the fingers at least one way.

    But a flat box lies on its large side, so it is too wide to grip around from above. The robot has to find a way.
    """
    if kind == "ball":
        half = np.full(3, rng.uniform(SMALLEST, WIDEST) / 2)
        shape, size = mujoco.mjtGeom.mjGEOM_SPHERE, (half[0],)
        points = _on_ball(rng) * half
    elif kind == "cylinder":
        radius, tall = rng.uniform(SMALLEST, WIDEST) / 2, rng.uniform(SMALLEST, LARGEST) / 2
        half, shape, size = np.array([radius, radius, tall]), mujoco.mjtGeom.mjGEOM_CYLINDER, (radius, tall)
        points = _on_ball(rng)
        points[:, :2] *= radius / np.linalg.norm(points[:, :2], axis=1)[:, None]  # on the round side
        points[:, 2] = rng.uniform(-tall, tall, POINTS)
        flat = rng.random(POINTS) < radius / (radius + 2 * tall)  # the ends' share of the surface
        points[flat, :2] *= np.sqrt(rng.random(flat.sum()))[:, None]
        points[flat, 2] = rng.choice([-tall, tall], flat.sum())
    else:
        low, high = ([SMALLEST] * 3, [WIDEST, LARGEST, LARGEST]) if kind == "box" else ([SMALLEST, WIDEST, WIDEST], [THICKEST, LARGEST, LARGEST])
        half = rng.uniform(low, high)[rng.permutation(3)] / 2
        shape, size = mujoco.mjtGeom.mjGEOM_BOX, tuple(half)
        points = rng.uniform(-half, half, (POINTS, 3))
        face = rng.choice(3, POINTS, p=(1 / half) / (1 / half).sum())  # the larger a face, the more points
        points[np.arange(POINTS), face] = rng.choice([-1, 1], POINTS) * half[face]
    mass = np.exp(rng.uniform(np.log(LIGHTEST), np.log(HEAVIEST)))
    item = Item(NAME, mass, (0.5, 0.0), (Shape(shape, size, 0.0, tuple(rng.uniform(0.2, 0.9, 3))),), 2 * half.min())
    return Thing(kind, item, 2 * half, points)


def _on_ball(rng: np.random.Generator) -> np.ndarray:
    points = rng.normal(size=(POINTS, 3))
    return points / np.linalg.norm(points, axis=1)[:, None]
