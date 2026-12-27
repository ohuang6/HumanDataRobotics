"""Inverse kinematics: gripper pose in, joint angles out."""

import numpy as np

from hdr.kinematics.panda import JOINT_HIGH, JOINT_LOW, forward_kinematics, jacobian
from hdr.kinematics.transforms import rotation_to_vector
from hdr.sim.scene import HOME_ARM_QPOS

DAMPING = 0.03  # keeps steps sensible when the arm is nearly straight
MAX_STEP = 0.3  # radians per iteration; the Jacobian is only accurate nearby
POSTURE_GAIN = 0.1  # how strongly the spare joint is pulled towards the home posture


def pose_error(T_now: np.ndarray, T_target: np.ndarray) -> np.ndarray:
    """What is left to do: 3 numbers of movement (m), then 3 of rotation (rad)."""
    move = T_target[:3, 3] - T_now[:3, 3]
    turn = rotation_to_vector(T_target[:3, :3] @ T_now[:3, :3].T)
    return np.concatenate([move, turn])


def _step(q: np.ndarray, error: np.ndarray) -> np.ndarray:
    """Joint angles a little closer to removing the error."""
    J = jacobian(q)
    # Damped least squares: solve J @ dq = error, without huge steps near singularities
    dq = J.T @ np.linalg.solve(J @ J.T + DAMPING**2 * np.eye(6), error)
    # 7 joints, 6 numbers to match: one spare motion leaves the gripper still ("swing the
    # elbow"). Use it to drift towards home, away from the joint limits.
    leaves_gripper_still = np.eye(7) - np.linalg.pinv(J) @ J
    dq += leaves_gripper_still @ (POSTURE_GAIN * (HOME_ARM_QPOS - q))
    dq *= min(1.0, MAX_STEP / max(np.abs(dq).max(), 1e-12))
    return np.clip(q + dq, JOINT_LOW, JOINT_HIGH)


def solve_ik(T_target, q_start, max_iterations=100, position_tol=1e-4, rotation_tol=1e-3) -> np.ndarray | None:
    """Joint angles that put the tool point at `T_target`, or None if none were found.

    Starts from `q_start` and repeats: measure the error, compute the Jacobian, solve for a
    joint step that shrinks the error, take the step.
    """
    q = np.array(q_start, dtype=float)
    for _ in range(max_iterations):
        error = pose_error(forward_kinematics(q), T_target)
        if np.linalg.norm(error[:3]) < position_tol and np.linalg.norm(error[3:]) < rotation_tol:
            return q
        q = _step(q, error)
    return None


def closest_ik(T_target, q_start, max_change: float, iterations=60) -> np.ndarray:
    """Joint angles that get as near to `T_target` as we can find, for when it may be out of reach.

    No joint moves more than `max_change` radians. Being 1 radian off counts as much as 10 cm.
    """
    q_start = np.asarray(q_start, dtype=float)
    q = best = q_start
    smallest = np.inf
    for _ in range(iterations):
        error = pose_error(forward_kinematics(q), T_target)
        size = np.linalg.norm(error[:3]) + 0.1 * np.linalg.norm(error[3:])
        if size < smallest:
            smallest, best = size, q
        if size < 2e-4:
            break
        q = _step(q, error)
    change = best - q_start
    return q_start + change * min(1.0, max_change / max(np.abs(change).max(), 1e-12))
