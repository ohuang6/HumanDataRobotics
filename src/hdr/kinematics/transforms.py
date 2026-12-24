"""4x4 transformation matrices.

T_ab is the pose of frame b measured in frame a:

    T_ab = | R  p |    columns of R: b's x, y, z axes written in a's frame
           | 0  1 |    p: b's origin in a's frame

Chain them by matching the inner letters:  T_ac = T_ab @ T_bc
"""

import numpy as np


def rot_x(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def make_transform(rotation=np.eye(3), position=(0, 0, 0)) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = rotation
    T[:3, 3] = position
    return T


def invert(T: np.ndarray) -> np.ndarray:
    """T_ab -> T_ba. A rotation's inverse is its transpose, so no general matrix inverse is needed."""
    R, p = T[:3, :3], T[:3, 3]
    return make_transform(R.T, -R.T @ p)


def transform_point(T_ab: np.ndarray, point_b) -> np.ndarray:
    """Re-express a point known in frame b in frame a."""
    return T_ab[:3, :3] @ np.asarray(point_b) + T_ab[:3, 3]


def rotation_to_vector(R: np.ndarray) -> np.ndarray:
    """Write a rotation as one arrow: it points along the axis turned about, and its length is the angle."""
    sine_axis = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    sine, cosine = np.linalg.norm(sine_axis), (np.trace(R) - 1) / 2
    angle = np.arctan2(sine, cosine)
    if sine > 1e-6:
        return sine_axis * (angle / sine)
    if cosine > 0:
        return sine_axis  # no rotation, or a tiny one
    # Half turn: the line above loses the axis, but R + I = 2 * axis * axis^T still has it
    column = (R + np.eye(3))[:, np.argmax(np.diag(R))]
    return column / np.linalg.norm(column) * np.pi


def vector_to_rotation(vector) -> np.ndarray:
    """Inverse of `rotation_to_vector` (Rodrigues' formula)."""
    angle = np.linalg.norm(vector)
    if angle < 1e-12:
        return np.eye(3)
    x, y, z = np.asarray(vector) / angle
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K
