"""When, and where, does a hand pick something up? Worked out from the hand alone.

Every pickup looks alike: the hand comes down, the fingers close until something stops them, and
the hand goes up with the gap between thumb and fingers unchanged. Whatever was picked up was
between the fingertips at that moment.
"""

from dataclasses import dataclass

import numpy as np

from hdr.data.dexycb import INDEX_TIP, MIDDLE_TIP, THUMB_TIP
from hdr.vision.reconstruct import MAX_MISS, fill_gaps, pick_hand
from hdr.vision.triangulate import triangulate_by_vote

LIFT = 0.05  # metres the hand must rise after the grab
DIP = 0.02  # metres the hand must come down first. Little, because tall things are grabbed high up
STILL_LOW = 0.015  # metres; the grab is the last moment the hand is this close to its lowest point
SMOOTH = 5  # frames


@dataclass(frozen=True)
class Grab:
    frame: int  # when the fingers have closed, just before the lift
    lifted: int  # when the hand has risen by LIFT
    point: np.ndarray  # (3,) the middle between the thumb and the fingertips at the grab
    gap: float  # metres between them


def scene_middle(table_from_cameras) -> np.ndarray:
    """The point that the cameras look at: the one closest to all their lines of sight."""
    across = [np.eye(3) - np.outer(pose[:3, 2], pose[:3, 2]) for pose in table_from_cameras]
    return np.linalg.solve(sum(across), sum(a @ pose[:3, 3] for a, pose in zip(across, table_from_cameras, strict=True)))


def hand_in_3d(found, camera_matrices, table_from_cameras) -> np.ndarray:
    """(frames, 21, 3) joints of the hand nearest the middle of the scene, from every hand each camera found."""
    middle = scene_middle(table_from_cameras)
    pixels = pick_hand(found, np.tile(middle, (found.shape[1], 1)), camera_matrices, table_from_cameras)
    return fill_gaps(triangulate_by_vote(pixels, camera_matrices, table_from_cameras, worst=MAX_MISS)[0])


def _smooth(values: np.ndarray) -> np.ndarray:
    """The middle value of each few neighbouring frames, so that one bad frame does not matter."""
    padded = np.pad(values, (SMOOTH // 2, SMOOTH // 2), mode="edge")
    return np.nanmedian(np.lib.stride_tricks.sliding_window_view(padded, SMOOTH), axis=-1)


def _dips(height: np.ndarray) -> list[tuple[int, int]]:
    """Every time the hand came down by DIP (or started low) and went up by LIFT: (lowest frame, frame when risen)."""
    dips, low, high = [], 0, None
    for frame, now in enumerate(height):
        if high is None:  # going down, or still low
            low = frame if now < height[low] else low
            if now > height[low] + LIFT:
                dips.append((low, frame))
                high = now
        else:  # going up, until it has come down by DIP
            high = max(high, now)
            if now < high - DIP:
                low, high = frame, None
    return dips


def find_grab(hand: np.ndarray) -> Grab | None:
    """The pickup in a hand's motion (frames, 21, 3), or None if the hand never lifts anything."""
    thumb, fingers = hand[:, THUMB_TIP], hand[:, [INDEX_TIP, MIDDLE_TIP]].mean(axis=1)
    seen = np.flatnonzero(~np.isnan(thumb + fingers).any(axis=1))
    if len(seen) < 3 * SMOOTH:
        return None
    first, last = seen[0], seen[-1] + 1
    points = np.column_stack([_smooth(c) for c in ((thumb + fingers) / 2)[first:last].T])
    gaps = _smooth(np.linalg.norm(thumb - fingers, axis=1)[first:last])
    height = points[:, 2]
    dips = _dips(height)
    if not dips:
        return None
    lowest, lifted = dips[-1]  # earlier ones are the hand setting off from where it rested
    grab = lowest + np.flatnonzero(height[lowest:lifted] < height[lowest] + STILL_LOW)[-1]
    return Grab(int(first + grab), int(first + lifted), points[grab], float(gaps[grab]))
