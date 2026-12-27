"""Turn the same point seen by two or more cameras into one point in 3D.

A pixel only says which direction a point is in: a ray leaving the camera. Two cameras give two
rays, and the point is where they cross. No guess about the size of the hand is needed.
"""

from itertools import combinations

import numpy as np

from hdr.kinematics.transforms import invert


def project(points: np.ndarray, camera_matrix: np.ndarray, table_from_camera: np.ndarray) -> np.ndarray:
    """Pixels (..., 2) where 3D points (..., 3) in the table frame show up in a camera."""
    camera_from_table = invert(table_from_camera)
    seen = (points @ camera_from_table[:3, :3].T + camera_from_table[:3, 3]) @ camera_matrix.T
    return seen[..., :2] / seen[..., 2:]


def triangulate(pixels: np.ndarray, camera_matrices, table_from_cameras) -> tuple[np.ndarray, np.ndarray]:
    """3D points (..., 3) in the table frame from pixels (cameras, ..., 2), and how well they fit.

    With P = camera matrix x camera pose, a point X lands at u = (P0 . X) / (P2 . X), so
    (u P2 - P0) . X = 0, and the same for v with P1. Two cameras give four such equations for the
    three unknowns, solved by least squares.

    The second result (...) is how many pixels the answer misses by, in the worst camera. Large
    means the cameras disagree about where the point is, so do not trust it. A point that any
    camera did not find (NaN) comes back as NaN.
    """
    pixels = np.asarray(pixels, dtype=float)
    rows = []
    for seen, K, pose in zip(pixels, camera_matrices, table_from_cameras, strict=True):
        P = K @ invert(pose)[:3]
        rows += [seen[..., :1] * P[2] - P[0], seen[..., 1:] * P[2] - P[1]]
    A = np.stack(rows, axis=-2)
    A = A / np.linalg.norm(A[..., :3], axis=-1, keepdims=True)  # every equation counts the same

    found = ~np.isnan(A).any(axis=(-2, -1))
    points = np.full((*found.shape, 3), np.nan)
    points[found] = np.einsum("nij,nj->ni", np.linalg.pinv(A[found][..., :3]), -A[found][..., 3])
    misses = [
        np.linalg.norm(project(points, K, pose) - seen, axis=-1)
        for seen, K, pose in zip(pixels, camera_matrices, table_from_cameras, strict=True)
    ]
    return points, np.max(misses, axis=0)


def triangulate_by_vote(pixels, camera_matrices, table_from_cameras, agree: float = 10.0, worst: float = 20.0):
    """Like `triangulate`, but each point uses only the cameras that agree about it.

    With three or more cameras, one that is wrong (a hidden thumb, the wrong object) gets outvoted.
    For each point: the largest group of cameras that fits within `agree` pixels, or else the pair
    that fits best, if it is within `worst` pixels. Otherwise NaN. A camera that did not find the
    point is simply left out.
    """
    pixels = np.asarray(pixels, dtype=float)
    points = np.full((*pixels.shape[1:-1], 3), np.nan)
    misses = np.full(pixels.shape[1:-1], np.inf)
    best = np.full(pixels.shape[1:-1], np.inf)
    for size in range(len(pixels), 1, -1):
        for group in combinations(range(len(pixels)), size):
            some = list(group)
            found, miss = triangulate(
                pixels[some], [camera_matrices[c] for c in some], [table_from_cameras[c] for c in some]
            )
            # Bigger groups that agree win; pairs that only roughly agree come last
            rank = np.where(miss < agree, miss - 100.0 * size, np.where((size == 2) & (miss < worst), miss, np.inf))
            better = rank < best  # NaN is never better
            points[better], misses[better], best[better] = found[better], miss[better], rank[better]
    return points, np.where(np.isinf(misses), np.nan, misses)
