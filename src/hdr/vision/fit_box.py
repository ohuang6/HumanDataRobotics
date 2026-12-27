"""Where is an object of unknown shape, how is it turned, and how big is it? Wrap a box around it.

    Robot:   depth pixels -> 3D points -> drop the bad ones -> tightest box       (box_from_points)
    Videos:  the object's outline in each camera -> box that wraps them all      (box_from_outlines)

Both assume the object rests on the table (z = 0), so one side of the box is vertical.

Bad data must not twist the box, so nothing here depends on a single point or pixel: lonely points
are dropped first, and the box may leave out the outermost 1% on every side.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from hdr.kinematics.transforms import invert

ABOVE_TABLE = 0.005  # metres; lower points are the table's, seen where the mask is too big
CELL = 0.01  # metres; points this close to each other belong together
CROWD = 4  # a cell with fewer points than this is noise
CORNERS = np.array([[a, b, c] for a in (-0.5, 0.5) for b in (-0.5, 0.5) for c in (-0.5, 0.5)])
STICKING_OUT = 4  # a pixel of the object outside the box counts as much as this many empty ones inside
LEFT_OUT = 1.0  # percent of the points that may stick out of each side of the box


@dataclass(frozen=True)
class Box:
    centre: np.ndarray  # (3,)
    axes: np.ndarray  # (3, 3) one direction per column: the longest side first, the shortest last
    sizes: np.ndarray  # (3,) metres, in the same order

    @property
    def corners(self) -> np.ndarray:
        """(8, 3)"""
        return self.centre + (CORNERS * self.sizes) @ self.axes.T


def _box(x, y, turn, length, width, height) -> Box:
    c, s = np.cos(turn), np.sin(turn)
    axes, sizes = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]), np.array([length, width, height])
    order = np.argsort(-sizes, kind="stable")
    return Box(np.array([x, y, height / 2]), axes[:, order], sizes[order])


# From depth


def smooth_depth(depth: np.ndarray, mask: np.ndarray, reach: int = 2, jump: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    """Each object pixel's depth replaced by the middle value around it, and the mask without the misfits.

    Pixels right on an edge often read something between the object and what is behind it.
    """
    values = np.where(mask & (depth > 0), depth, np.nan)
    top, left = np.maximum(np.argwhere(mask).min(0) - reach, 0) if mask.any() else (0, 0)
    bottom, right = np.argwhere(mask).max(0) + reach + 1 if mask.any() else (0, 0)
    part = np.pad(values[top:bottom, left:right], reach, constant_values=np.nan)
    size = 2 * reach + 1
    around = np.lib.stride_tricks.sliding_window_view(part, (size, size)).reshape(*np.subtract(part.shape, 2 * reach), -1)
    count = (~np.isnan(around)).sum(-1)
    smooth, good = np.zeros_like(depth, dtype=float), np.zeros_like(mask)
    crop = values[top:bottom, left:right]
    use = ~np.isnan(crop) & (count >= size * size // 3)
    middle = np.zeros(crop.shape)
    middle[use] = np.nanmedian(around[use], axis=-1)
    good[top:bottom, left:right] = use & (np.abs(np.nan_to_num(crop) - middle) < jump + 0.03 * middle)
    smooth[top:bottom, left:right] = middle
    return smooth, good


def main_cluster(points: np.ndarray) -> np.ndarray:
    """Only the points of the biggest crowd. Strays, and clumps somewhere else, are dropped."""
    points = points[points[:, 2] > ABOVE_TABLE]
    if len(points) == 0:
        return points
    cells, cell_of, count = np.unique(np.floor(points / CELL).astype(int), axis=0, return_inverse=True, return_counts=True)
    cell_of = cell_of.ravel()
    waiting = {tuple(cell): i for i, cell in enumerate(cells) if count[i] >= CROWD}
    steps = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
    best, most = [], 0
    while waiting:
        cell, i = waiting.popitem()
        group, frontier = [i], [cell]
        while frontier:
            a, b, c = frontier.pop()
            for da, db, dc in steps:
                j = waiting.pop((a + da, b + db, c + dc), None)
                if j is not None:
                    group.append(j)
                    frontier.append((a + da, b + db, c + dc))
        if count[group].sum() > most:
            best, most = group, count[group].sum()
    return points[np.isin(cell_of, best)]


def box_from_points(points: np.ndarray) -> Box:
    """The tightest box standing on the table around 3D points (n, 3), ignoring bad points."""
    points = main_cluster(points)
    if len(points) < 30:
        raise ValueError("too few points on the object")
    # One point per 3 mm, so that the side nearest the camera does not count for more
    points = points[np.unique(np.floor(points / 0.003).astype(int), axis=0, return_index=True)[1]]
    turns = np.radians(np.arange(0, 90, 1.0))
    sides = np.stack([np.cos(turns), np.sin(turns)]), np.stack([-np.sin(turns), np.cos(turns)])
    low_high = [np.percentile(points[:, :2] @ side, [LEFT_OUT, 100 - LEFT_OUT], axis=0) for side in sides]
    lengths = [high - low for low, high in low_high]
    best = np.argmin(lengths[0] * lengths[1])
    middle = sum(low_high[k][:, best].mean() * sides[k][:, best] for k in (0, 1))
    return _box(*middle, turns[best], lengths[0][best], lengths[1][best], np.percentile(points[:, 2], 100 - LEFT_OUT))


# From outlines


def main_part(mask: np.ndarray) -> np.ndarray:
    """The mask's biggest piece, without thin threads."""
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    return (labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8) if count > 1 else mask


def draw(points: np.ndarray, view) -> np.ndarray:
    """The outline of a box with these corners, filled in, as one camera would see it."""
    mask, _, projection, corner = view
    seen = points @ projection[:, :3].T + projection[:, 3]
    pixels = seen[:, :2] / seen[:, 2:] - corner
    return cv2.fillConvexPoly(np.zeros_like(mask), cv2.convexHull(np.round(pixels * 16).astype(np.int32)), 1, shift=4)


def cropped(mask, camera_matrix, table_from_camera, margin: int | None = None) -> tuple:
    """What `draw` needs about one camera: the mask cut out of its picture, its area, the projection, and the cut's corner."""
    rows, columns = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    if margin is None:
        margin = max(np.ptp(rows), np.ptp(columns)) // 2 + 10
    top, left = max(rows[0] - margin, 0), max(columns[0] - margin, 0)
    part = np.ascontiguousarray(mask[top : rows[-1] + margin, left : columns[-1] + margin])
    return part, cv2.countNonZero(part), camera_matrix @ invert(table_from_camera)[:3], np.array([left, top])


def _wraps(numbers, views) -> np.ndarray:
    """For each camera, how well the box wraps the object: 1 if it holds all of it and nothing else.

    With everything counted once, a can would stick out of its box: the box's corners are empty, so
    a smaller box scores better. Counting what sticks out several times makes the box hold the whole
    object, and still not grow for a few stray pixels.
    """
    corners, result = _box(*numbers).corners, []
    for view in views:
        mask, area = view[:2]
        drawn = draw(corners, view)
        inside = cv2.countNonZero(drawn & mask)
        empty, sticks_out = cv2.countNonZero(drawn) - inside, area - inside
        result.append(inside / max(inside + empty + STICKING_OUT * sticks_out, 1))
    return np.array(result)


def _score(numbers, views) -> float:
    """Average over the cameras. With four or more cameras the worst is left out: it may follow the wrong thing."""
    if min(numbers[3:]) < 0.005:
        return 0.0
    scores = np.sort(_wraps(numbers, views))
    return float(scores[1 if len(scores) >= 4 else 0 :].mean())


def _start(masks, camera_matrices, table_from_cameras) -> np.ndarray:
    """Roughly where the object is: the point closest to every camera's line of sight, by majority."""
    lines = []
    for mask, matrix, place in zip(masks, camera_matrices, table_from_cameras, strict=True):
        v, u = np.argwhere(mask).mean(0)
        ray = place[:3, :3] @ np.linalg.solve(matrix, [u, v, 1.0])
        lines.append((place[:3, 3], np.eye(3) - np.outer(ray, ray) / (ray @ ray)))

    def meet(chosen):
        return np.linalg.solve(sum(across for _, across in chosen), sum(across @ eye for eye, across in chosen))

    pairs = [meet([a, b]) for i, a in enumerate(lines) for b in lines[i + 1 :]]
    misses = [np.median([np.linalg.norm(across @ (point - eye)) for eye, across in lines]) for point in pairs]
    return pairs[int(np.argmin(misses))]


def climb(numbers, step: float, score_of, scale=(1, 1, 10, 1, 1, 1)) -> tuple[float, np.ndarray]:
    """Change one number at a time as long as the score grows, then try smaller changes."""
    steps = step * np.array(scale, dtype=float)  # metres, except the third: radians
    score = score_of(numbers)
    while steps[0] > 0.0004:
        before = score
        for i in range(6):
            for sign in (1, -1):
                trial = numbers.copy()
                trial[i] += sign * steps[i]
                new = score_of(trial)
                if new > score:
                    numbers, score = trial, new
                    break
        if score <= before + 1e-5:
            steps = steps / 2
    return score, numbers


def box_from_outlines(masks, camera_matrices, table_from_cameras) -> Box:
    """The box standing on the table that wraps the object as tightly as possible in every camera.

    Overlapping the views' cones instead would give a shape that is too big, because it keeps all
    the space that no camera can rule out.
    """
    masks = [main_part(mask) for mask in masks]
    used = [i for i, mask in enumerate(masks) if mask.any()]
    masks, matrices, places = ([group[i] for i in used] for group in (masks, camera_matrices, table_from_cameras))
    if len(masks) < 2:
        raise ValueError("at least two cameras must see the object")
    views = [cropped(*view) for view in zip(masks, matrices, places, strict=True)]
    x, y, z = _start(masks, matrices, places)

    guesses = [np.array([x, y, turn, 0.08, 0.08, max(2 * z, 0.03)]) for turn in np.radians([0, 22.5, 45, 67.5])]
    fits = [climb(guess, 0.02, lambda numbers: _score(numbers, views)) for guess in guesses]
    return _box(*max(fits, key=lambda found: found[0])[1])
