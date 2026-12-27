"""From three videos of a pickup to where the hand and the can were in 3D, at every frame.

Uses the pictures, where the cameras are, and the can's size. Never uses DexYCB's labels.
"""

from itertools import combinations, product
from pathlib import Path

import numpy as np

from hdr.data.dexycb import Clip, camera_matrix, camera_poses, load_images, model_points
from hdr.kinematics.transforms import make_transform
from hdr.sim.scene import REPO_ROOT
from hdr.vision.fit_cylinder import sideways, track_cylinder
from hdr.vision.triangulate import project, triangulate, triangulate_by_vote

CAMERAS = ("841412060263", "932122062010", "932122060861")  # two sides about 76 degrees apart, and above
OBJECT_NAME = "a tomato soup can"
SEEN = REPO_ROOT / "data/seen"  # what each camera saw, kept because looking at the videos is slow
MAX_MISS = 20.0  # pixels; where all cameras disagree more than this, that joint is thrown away
WRONG_OBJECT = 40.0  # pixels; a camera this far from where the others see the can is following something else


def fill_gaps(values: np.ndarray) -> np.ndarray:
    """Straight lines across missing frames (NaN). Frames before the first and after the last stay missing."""
    filled, frames = values.copy(), np.arange(len(values))
    for column in filled.reshape(len(values), -1).T:  # each one is a view into `filled`
        seen = ~np.isnan(column)
        if seen.any():
            column[:] = np.interp(frames, frames[seen], column[seen], left=np.nan, right=np.nan)
    return filled


def pick_hand(found, near, matrices, places) -> np.ndarray:
    """(cameras, frames, 21, 2) The hand that does the picking up, out of all the hands found.

    `found` is (cameras, frames, hands, 21, 2). People have two hands, and a camera may find the
    wrong one. Try every pair of hands from two cameras. If the two agree, see which other cameras
    show the same hand. Take the hand nearest to `near` (frames, 3), and if several are about as
    near, the one that more cameras agree on.
    """
    cameras, frames, hands = found.shape[:3]
    picked = np.full((cameras, frames, 21, 2), np.nan)
    best = np.full(frames, np.inf)
    for a, b in combinations(range(cameras), 2):
        for i, j in product(range(hands), repeat=2):
            pair = [found[a, :, i], found[b, :, j]]
            points, miss = triangulate(pair, [matrices[a], matrices[b]], [places[a], places[b]])
            agree = np.median(miss, axis=1) < MAX_MISS  # NaN does not count
            views = np.full_like(picked, np.nan)
            views[a], views[b] = pair
            for c in set(range(cameras)) - {a, b}:
                off = np.linalg.norm(found[c] - project(points, matrices[c], places[c])[:, None], axis=-1)
                off = np.nan_to_num(np.median(off, axis=-1), nan=np.inf)  # (frames, hands)
                match = off.argmin(axis=1)
                same = off.min(axis=1) < 2 * MAX_MISS
                views[c, same] = found[c, same, match[same]]
            seen_by = (~np.isnan(views[:, :, 0, 0])).sum(axis=0)
            score = np.linalg.norm(points.mean(axis=1) - near, axis=1) - 0.05 * seen_by
            better = agree & (score < best)
            picked[:, better], best[better] = views[:, better], score[better]
    return picked


def middles(masks) -> np.ndarray:
    """(frames, 2) The middle pixel of each mask. Frames where nothing is visible are filled in."""
    points = [np.argwhere(mask).mean(axis=0)[::-1] if mask.any() else [np.nan, np.nan] for mask in masks]
    return fill_gaps(np.array(points, dtype=float))


def _off(point, pixel, matrix, place) -> float:
    """How many pixels away from `pixel` a 3D point shows up."""
    return float(np.linalg.norm(project(point, matrix, place) - pixel))


def locate(folder: Path, masks, found_hands, cameras=CAMERAS) -> Clip:
    """Combine what each camera saw: masks (cameras, frames, h, w) and hands (cameras, frames, hands, 21, 2)."""
    poses = camera_poses(folder)
    matrices, places = [camera_matrix(c) for c in cameras], [poses[c] for c in cameras]
    can_pixels = np.array([middles(mask) for mask in masks])
    start, _ = triangulate_by_vote(can_pixels[:, :1], matrices, places)
    right = [c for c in range(len(masks)) if _off(start[0], can_pixels[c, 0], matrices[c], places[c]) < WRONG_OBJECT]
    can_roughly, _ = triangulate_by_vote(can_pixels[right], [matrices[c] for c in right], [places[c] for c in right])
    can_roughly = fill_gaps(can_roughly)
    hand_pixels = pick_hand(found_hands, can_roughly, matrices, places)
    hand, _ = triangulate_by_vote(hand_pixels, matrices, places, worst=MAX_MISS)
    hand = fill_gaps(hand)
    hand[np.isnan(hand).any(axis=(1, 2))] = np.nan  # keep only frames with a whole hand

    points = model_points()
    middle, size = (points.min(0) + points.max(0)) / 2, np.ptp(points, axis=0)
    centres, axes = track_cylinder(
        [masks[c] for c in right],
        [hand_pixels[c] for c in right],
        size[:2].mean() / 2,
        size[2],
        [matrices[c] for c in right],
        [places[c] for c in right],
    )
    if axes[0, 2] < 0:  # either end could be up; choose one, and keep it for the whole clip
        axes = -axes
    # How far the can is rolled about its own axis cannot be seen in an outline, and does not matter
    can = [make_transform(np.column_stack([*sideways(a), a]), c) for c, a in zip(centres, axes, strict=True)]
    end = np.flatnonzero(~np.isnan(hand[:, 0, 0])).max(initial=0) + 1
    return Clip(folder.name, hand[:end], (np.array(can) @ make_transform(position=-middle))[:end])  # stop when the hand leaves


def see(folder: Path, camera: str) -> tuple[np.ndarray, np.ndarray]:
    """What one camera sees: the can's mask and the joints of every hand in pixels, for every frame."""
    from hdr.vision.hand_tracking import find_hands  # these two are slow to load
    from hdr.vision.object_masks import find_box, track_masks

    images = load_images(folder, camera)
    box, _ = find_box(images[0], OBJECT_NAME)
    return track_masks(images, box), find_hands(images)


def load_seen(folder: Path) -> Clip:
    """The clip in 3D, from what scripts/reconstruct_clips.py saved."""
    path = SEEN / f"{folder.name}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run scripts/reconstruct_clips.py first.")
    with np.load(path) as seen:
        return locate(folder, np.unpackbits(seen["masks"], axis=-1).astype(bool), seen["hands"])
