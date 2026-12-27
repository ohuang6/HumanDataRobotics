"""Pickups of any object, as worked out from the videos by the two scripts below. No labels.

scripts/find_picked_objects.py     hands, the grab, and the object's outline in the first picture
scripts/follow_picked_objects.py   the object's box, and where it was at every moment
"""

from pathlib import Path

import numpy as np

from hdr.data.dexycb import INDEX_TIP, MIDDLE_TIP, THUMB_TIP, WRIST, Clip, camera_matrix, camera_poses
from hdr.kinematics.transforms import make_transform, rotation_to_vector, vector_to_rotation
from hdr.sim.scene import REPO_ROOT
from hdr.vision.find_grab import hand_in_3d
from hdr.vision.fit_box import CORNERS, Box, box_from_outlines
from hdr.vision.follow_object import follow
from hdr.vision.reconstruct import CAMERAS

HANDS, PICKED, FOLLOWED, PICKUPS = (REPO_ROOT / "data" / name for name in ("hands", "picked", "followed", "pickups"))

NEEDED = [WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_TIP]


def box_pose(box: Box) -> np.ndarray:
    """4x4 pose of a box: its middle, with x along the longest side and z along the shortest."""
    x, _, z = box.axes.T
    return make_transform(np.column_stack([x, np.cross(z, x), z]), box.centre)


def every_frame(frames: np.ndarray, motions: np.ndarray, count: int) -> np.ndarray:
    """Motions known at some frames, spread evenly over all of the first `count` frames.

    Nothing moves between the first picture and the second one that was looked at, just before the grab.
    """
    result = np.empty((count, 4, 4))
    for frame in range(count):
        after = min(int(np.searchsorted(frames, frame)), len(frames) - 1)
        before = max(after - 1, 0) if frames[after] != frame else after
        a, b = motions[before], motions[after]
        part = np.clip((frame - frames[before]) / max(frames[after] - frames[before], 1), 0, 1)
        turn = rotation_to_vector(a[:3, :3].T @ b[:3, :3])
        result[frame] = make_transform(a[:3, :3] @ vector_to_rotation(part * turn), a[:3, 3] + part * (b[:3, 3] - a[:3, 3]))
    return result


def work_out(folder: Path) -> tuple[Clip, np.ndarray]:
    """The hand and the object's box at every frame, up to the last one looked at, and the box's sizes."""
    poses = camera_poses(folder)
    matrices, places = [camera_matrix(c) for c in CAMERAS], [poses[c] for c in CAMERAS]
    with np.load(HANDS / f"{folder.name}.npz") as saved:
        hand = hand_in_3d(saved["hands"].astype(float), matrices, places)
    with np.load(FOLLOWED / f"{folder.name}.npz") as saved:
        masks, frames = np.unpackbits(saved["masks"], axis=-1).astype(bool), saved["frames"]
    box = box_from_outlines(masks[:, 0], matrices, places)
    motions = follow(box, masks, hand[frames], matrices, places)
    hand[np.isnan(hand[:, NEEDED]).any(axis=(1, 2))] = np.nan  # a hand without its fingertips is no use
    end = min(np.flatnonzero(~np.isnan(hand[:, 0, 0]))[-1], frames[-1]) + 1  # stop when the hand leaves
    return Clip(folder.name, hand[:end], every_frame(frames, motions, end) @ box_pose(box)), box.sizes


def save_pickup(folder: Path) -> None:
    clip, sizes = work_out(folder)
    np.savez_compressed(PICKUPS / f"{folder.name}.npz", hand=clip.hand, box_pose=clip.object_pose, sizes=sizes)


def load_pickup(folder: Path) -> tuple[Clip, np.ndarray]:
    """The clip, and the box's side lengths: longest first."""
    with np.load(PICKUPS / f"{folder.name}.npz") as saved:
        return Clip(folder.name, saved["hand"], saved["box_pose"]), saved["sizes"]


def box_points(sizes: np.ndarray) -> np.ndarray:
    """The box's corners, seen from its middle."""
    return CORNERS * sizes
