"""Turn raw demos into training labels: what the gripper does over the next moment.

An action is four numbers:
    dx, dy, dz    how far the gripper moves (metres), along the gripper's own axes
    opening       how far apart the jaws are at the end of the move (metres, 0 to 0.08)

The gripper's own axes are used because the wrist camera turns with it, so "left" in the picture
always means the same action. The gripper always points straight down for now, so there is no
rotation in the action. That has to be added before using human data.
"""

import numpy as np

from hdr.data.demos import LOG_PERIOD

HORIZON = 0.2  # seconds each action looks ahead
ACTION_NAMES = ("dx", "dy", "dz", "opening")


def label_demo(demo, horizon: float = HORIZON) -> np.ndarray:
    """One action per row of the demo, shape (rows, 4).

    Rows near the end look past the recording. They use its last row, where the gripper is
    holding still.
    """
    ahead = round(horizon / LOG_PERIOD)
    if ahead < 1:
        raise ValueError(f"the horizon must be at least {LOG_PERIOD} seconds")
    position, rotation = demo["gripper_position"], demo["gripper_rotation"]
    later = np.minimum(np.arange(len(position)) + ahead, len(position) - 1)
    move_in_base = position[later] - position
    move = np.einsum("nji,nj->ni", rotation, move_in_base)  # R transposed: base axes to gripper axes
    opening = demo["finger_positions"][later].sum(axis=1)
    return np.column_stack([move, opening])


def apply_action(last_target: np.ndarray, action: np.ndarray) -> tuple[np.ndarray, float]:
    """The next gripper pose to command, and the command for each finger.

    `last_target` is the pose we last commanded, not where the gripper is now. The arm trails its
    commands, so starting from its actual position would lose part of every move.
    """
    target = last_target.copy()
    target[:3, 3] += last_target[:3, :3] @ action[:3]
    return target, float(action[3]) / 2
