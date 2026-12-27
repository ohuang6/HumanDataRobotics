"""Work out where a can is, and which way it points, from its outline in two or more cameras.

We know the can's size. So we imagine a cylinder of that size, work out what its outline would look
like to each camera, and move and tilt it until those outlines land on the real ones. Where the
hand hides the can, the edge we see is the hand's, so those parts of the outline are ignored.
"""

import cv2
import numpy as np

from hdr.vision.triangulate import project, triangulate

FINGER_PIXELS = 18  # how thick to draw the hand when hiding outlines behind it
OUTLIER_PIXELS = 3.0  # edge points further off than this count for less and less
STEADY_POSITION, STEADY_ANGLE = 0.02, 0.2  # metres and radians a can may easily change by per frame
EDGE_POINTS = 80
# Directions to try when we have no idea how the can lies: upright, flat and leaning
DIRECTIONS = np.array(
    [[0, 0, 1.0]]
    + [[np.cos(t) * np.cos(e), np.sin(t) * np.cos(e), np.sin(e)] for t in np.radians(np.arange(0, 180, 30)) for e in (0, 0.8)]
)
PALM = [0, 1, 5, 9, 13, 17]
BONES = [(0 if joint % 4 == 1 else joint - 1, joint) for joint in range(1, 21)]


def hand_cover(hand_pixels: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Roughly the pixels a hand hides, drawn from its 21 joints."""
    cover = np.zeros(shape, dtype=np.uint8)
    if not np.isnan(hand_pixels).any():
        joints = hand_pixels.round().astype(np.int32)
        cv2.fillConvexPoly(cover, cv2.convexHull(joints[PALM]), 1)
        for a, b in BONES:
            cv2.line(cover, joints[a].tolist(), joints[b].tolist(), 1, FINGER_PIXELS)
    return cover.astype(bool)


def visible_edge(mask: np.ndarray, cover: np.ndarray | None = None) -> np.ndarray:
    """Points (n, 2) spread along the edge of a mask, without the parts next to the hand."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.empty((0, 2))
    edge = max(contours, key=len)[:, 0]
    height, width = mask.shape
    keep = (edge > 1).all(axis=1) & (edge[:, 0] < width - 2) & (edge[:, 1] < height - 2)
    if cover is not None:
        keep &= ~cover[edge[:, 1], edge[:, 0]]
    edge = edge[keep]
    return edge[np.linspace(0, len(edge) - 1, min(EDGE_POINTS, len(edge))).astype(int)].astype(float)


def sideways(axis: np.ndarray) -> np.ndarray:
    """Two directions (2, 3) at right angles to the axis and to each other."""
    a = np.cross(axis, np.eye(3)[np.abs(axis).argmin()])
    a /= np.linalg.norm(a)
    return np.array([a, np.cross(axis, a)])


def cylinder_outline(centre, axis, radius, height, camera_matrix, table_from_camera) -> np.ndarray:
    """Corner pixels of a cylinder's outline: the shape around its two round ends."""
    angles = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    rim = radius * np.column_stack([np.cos(angles), np.sin(angles)]) @ sideways(axis)
    ends = centre + np.concatenate([rim + axis * height / 2, rim - axis * height / 2])
    return cv2.convexHull(project(ends, camera_matrix, table_from_camera).astype(np.float32))[:, 0].astype(float)


def outline_misses(points: np.ndarray, outline: np.ndarray) -> np.ndarray:
    """How far each point is outside (+) or inside (-) an outline, in pixels."""
    along = np.roll(outline, -1, axis=0) - outline
    outward = np.column_stack([along[:, 1], -along[:, 0]]) / (np.linalg.norm(along, axis=1, keepdims=True) + 1e-12)
    outward *= np.sign(((outline - outline.mean(axis=0)) * outward).sum())
    # The mask's edge pixels are inside the object, half a pixel from its real edge
    return ((points[:, None] - outline) * outward).sum(axis=2).max(axis=1) + 0.5


def best_fit(misses, centre, axis, rounds: int):
    """Gauss-Newton: nudge the 3 position and 2 tilt numbers until `misses(centre, axis)` are small.

    Misses are in pixels, or scaled to be comparable. Returns the centre, the axis and a score
    (lower is better).
    """
    scale = np.array([0.01] * 3 + [0.1] * 2)

    def moved(step):
        new_axis = axis + step[3:] @ sideways(axis)
        return centre + step[:3], new_axis / np.linalg.norm(new_axis)

    for _ in range(rounds):
        now = misses(centre, axis)
        slopes = np.column_stack([(misses(*moved(s)) - now) / 0.01 for s in np.diag(scale) * 0.01])
        weights = 1 / (1 + (now / OUTLIER_PIXELS) ** 2)
        step = np.linalg.solve(slopes.T * weights @ slopes + 0.005 * len(now) * np.eye(5), -slopes.T * weights @ now)
        centre, axis = moved(np.clip(step, -3, 3) * scale)
    return centre, axis, float(np.log1p((misses(centre, axis) / OUTLIER_PIXELS) ** 2).mean())


def steadiness(centre, axis, expected_centre, expected_axis, count: int) -> np.ndarray:
    """Extra misses that gently hold the can near where it is expected to be."""
    change = [(centre - expected_centre) / STEADY_POSITION, (axis - expected_axis) / STEADY_ANGLE]
    return np.concatenate(change) * np.sqrt(count) * 0.3


def _refine(centre, axis, edges, size, cameras, steady: bool, rounds: int):
    start, count = (centre, axis), sum(map(len, edges))

    def misses(centre, axis):
        pixels = [outline_misses(e, cylinder_outline(centre, axis, *size, *c)) for e, c in zip(edges, cameras) if len(e)]
        return np.concatenate([*pixels, steadiness(centre, axis, *start, count)] if steady else pixels)

    return best_fit(misses, centre, axis, rounds)


def track_cylinder(masks, hands, radius, height, camera_matrices, table_from_cameras):
    """Centre (frames, 3) and axis (frames, 3) of a can in the table frame.

    `masks` is (cameras, frames, h, w), and `hands` is the hand's joints in pixels, (cameras,
    frames, 21, 2), or None. The can looks the same upside down, so the axis may point either way.
    """
    size, cameras = (radius, height), list(zip(camera_matrices, table_from_cameras, strict=True))
    centres, axes = [], []
    for frame in range(len(masks[0])):
        edges = []
        for camera, mask in enumerate(masks):
            cover = None if hands is None else hand_cover(hands[camera][frame], mask[frame].shape)
            edges.append(visible_edge(mask[frame], cover))
        if frame == 0:
            middles = [np.argwhere(mask[0]).mean(axis=0)[::-1] for mask in masks]
            guess, _ = triangulate(middles, camera_matrices, table_from_cameras)
            fits = [_refine(guess, a, edges, size, cameras, steady=False, rounds=15) for a in DIRECTIONS]
            centre, axis, _ = min(fits, key=lambda fit: fit[2])
        elif sum(map(len, edges)) >= 10:
            centre, axis, _ = _refine(centre, axis, edges, size, cameras, steady=True, rounds=8)
        centres.append(centre)
        axes.append(axis)
    return np.array(centres), np.array(axes)
