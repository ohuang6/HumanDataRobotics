"""Kinematics of the Franka Panda: where the gripper is, and how each joint moves it."""

import numpy as np

from hdr.kinematics.transforms import make_transform, rot_x, rot_z
from hdr.sim.scene import HAND_TO_TCP

QUARTER = np.pi / 2

# The fixed part of each joint: where its frame sits on the previous link when the motor
# is at zero. The tilts line each frame's z axis up with its own motor.
JOINT_OFFSETS = (
    make_transform(np.eye(3), (0, 0, 0.333)),  # base  -> link1
    make_transform(rot_x(-QUARTER), (0, 0, 0)),  # link1 -> link2
    make_transform(rot_x(QUARTER), (0, -0.316, 0)),  # link2 -> link3
    make_transform(rot_x(QUARTER), (0.0825, 0, 0)),  # link3 -> link4
    make_transform(rot_x(-QUARTER), (-0.0825, 0.384, 0)),  # link4 -> link5
    make_transform(rot_x(QUARTER), (0, 0, 0)),  # link5 -> link6
    make_transform(rot_x(QUARTER), (0.088, 0, 0)),  # link6 -> link7
)
LINK7_TO_HAND = make_transform(rot_z(-np.pi / 4), (0, 0, 0.107))  # no motor
HAND_TO_TCP_TRANSFORM = make_transform(np.eye(3), (0, 0, HAND_TO_TCP))  # no motor

# How far each joint can turn, in radians.
JOINT_LOW = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
JOINT_HIGH = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])

FRAMES = ("link1", "link2", "link3", "link4", "link5", "link6", "link7", "hand", "tcp")


def joint_transform(index: int, angle: float) -> np.ndarray:
    """Pose of joint `index` (0-6) relative to the previous link: go to the joint, then turn."""
    return JOINT_OFFSETS[index] @ make_transform(rot_z(angle))


def all_frames(q) -> dict[str, np.ndarray]:
    """Pose of every frame in the base frame, for 7 joint angles in radians."""
    q = np.asarray(q, dtype=float)
    if q.shape != (7,):
        raise ValueError(f"expected 7 joint angles, got shape {q.shape}")
    steps = [joint_transform(i, angle) for i, angle in enumerate(q)]
    steps += [LINK7_TO_HAND, HAND_TO_TCP_TRANSFORM]

    poses, T = {}, np.eye(4)
    for name, step in zip(FRAMES, steps, strict=True):
        T = T @ step
        poses[name] = T
    return poses


def forward_kinematics(q) -> np.ndarray:
    """Pose of the tool point (midway between the fingertips) in the base frame."""
    return all_frames(q)["tcp"]


def jacobian(q) -> np.ndarray:
    """6x7 matrix: how the tool point moves (rows 0-2) and turns (rows 3-5) per radian of each joint.

    Joint k turns about its own z axis, so the tool point swings around that axis:
        column k = [ z_k x (p_tcp - p_k) ]
                   [         z_k         ]
    """
    frames = all_frames(q)
    p_tcp = frames["tcp"][:3, 3]
    J = np.zeros((6, 7))
    for k in range(7):
        T = frames[f"link{k + 1}"]
        z, p = T[:3, 2], T[:3, 3]
        J[:3, k] = np.cross(z, p_tcp - p)
        J[3:, k] = z
    return J
