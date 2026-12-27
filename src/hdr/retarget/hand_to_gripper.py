"""Turn a human pickup into a gripper motion the robot can follow.

The thumb becomes one finger of the gripper, and the index and middle fingers together become
the other. The jaws open along the line between them.
"""

from dataclasses import dataclass

import numpy as np

from hdr.data.dexycb import FRAMES_PER_SECOND, INDEX_TIP, MIDDLE_TIP, THUMB_TIP, WRIST, Clip
from hdr.kinematics.transforms import make_transform
from hdr.learn.state import SQUEEZE, Motion, make_states
from hdr.sim.scene import FINGER_OPEN

MAX_OPENING = 2 * FINGER_OPEN
FINGERTIP_DEPTH = 0.004  # metres from a labelled fingertip to the skin, roughly
SMOOTHING = 2.0  # frames; evens out small jumps in the hand labels
LIFTED = 0.005  # metres the object must rise to count as moving

# Where DexYCB's table goes in front of our robot. The person reaches along the table's -y, and
# the robot reaches along +x, so the table is turned a quarter turn.
ROBOT_FROM_TABLE = make_transform(np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float), (0.76, -0.54, 0.0))


@dataclass(frozen=True)
class GripperMotion:
    times: np.ndarray  # seconds, from the first frame that shows the hand
    poses: np.ndarray  # (frames, 4, 4) gripper pose in the robot's base frame
    openings: np.ndarray  # metres between the jaws, to command: the widths, but tighter while holding, to press
    widths: np.ndarray  # metres between the jaws, as a state: the object's own width while holding it
    object_poses: np.ndarray  # (frames, 4, 4) the same stand-in cylinder as object_start, over time
    object_start: np.ndarray  # 4x4 pose of a cylinder standing in for the can: origin mid-can, z along it
    object_heights: np.ndarray  # metres the real object has risen, per frame
    grasp_frame: int  # the last frame before the object leaves the table
    first_frame: int  # the clip's frame that these arrays start at
    grasp_width: float  # metres the object measures where the person held it


def smooth(values: np.ndarray, width: float) -> np.ndarray:
    """Gaussian average over time, with the ends held."""
    reach = int(np.ceil(3 * width))
    weights = np.exp(-0.5 * (np.arange(-reach, reach + 1) / width) ** 2)
    padded = np.concatenate([np.repeat(values[:1], reach, 0), values, np.repeat(values[-1:], reach, 0)])
    return np.apply_along_axis(np.convolve, 0, padded, weights / weights.sum(), "valid")


def gripper_rotation(jaw_line: np.ndarray, reach: np.ndarray) -> np.ndarray:
    """Axes of a gripper that reaches along `reach` (z) and opens along `jaw_line` (y)."""
    z = reach / np.linalg.norm(reach)
    y = jaw_line - (jaw_line @ z) * z
    y /= np.linalg.norm(y)
    return np.column_stack([np.cross(y, z), y, z])


def retarget(clip: Clip, points: np.ndarray, point_down: bool = True) -> GripperMotion:
    """`points` is the object's scanned surface. With `point_down` the gripper always reaches
    straight down, as it did in version 1. Otherwise it reaches the way the hand did."""
    centre = (points.min(0) + points.max(0)) / 2
    width = np.ptp(points, axis=0)[:2].mean()

    seen = np.flatnonzero(~np.isnan(clip.hand[:, 0, 0]))
    first = seen[0]
    if not np.array_equal(seen, np.arange(first, len(clip.hand))):
        raise ValueError(f"{clip.name}: the hand disappears partway through")

    # The real table is a few millimetres off the marker's height: put the resting object at zero
    start = clip.object_pose[0]
    table_height = (points @ start[:3, :3].T + start[:3, 3])[:, 2].min()
    robot_from_table = ROBOT_FROM_TABLE @ make_transform(position=(0, 0, -table_height))
    hand = clip.hand[first:] @ robot_from_table[:3, :3].T + robot_from_table[:3, 3]
    objects = robot_from_table @ clip.object_pose @ make_transform(position=centre)
    heights = objects[first:, 2, 3] - objects[0, 2, 3]

    thumb, fingers = hand[:, THUMB_TIP], hand[:, [INDEX_TIP, MIDDLE_TIP]].mean(axis=1)
    thumb, fingers, wrist = (smooth(p, SMOOTHING) for p in (thumb, fingers, hand[:, WRIST]))
    middle, jaw_line = (thumb + fingers) / 2, thumb - fingers
    gap = np.linalg.norm(jaw_line, axis=1)

    # The labelled fingertips are inside the fingers, so they stay further apart than the object
    # is wide. While holding, that extra distance shows; take it off everywhere.
    grasp = int(np.argmax(heights > LIFTED)) - 1
    holding_gap = np.median(gap[grasp + 5 :])
    widths = np.clip(gap - holding_gap + width, 0, MAX_OPENING)
    # Tighter only once it is held. Tighter on the way in, and the jaws hit the object
    openings = np.clip(widths - SQUEEZE * (np.arange(len(widths)) >= grasp), 0, MAX_OPENING)

    poses = []
    for i in range(len(hand)):
        reach = np.array([0.0, 0, -1]) if point_down else middle[i] - wrist[i]
        poses.append(make_transform(gripper_rotation(jaw_line[i], reach), middle[i]))
    poses = np.array(poses)
    # The gripper is the same after half a turn. Pick the version nearest to the home pose.
    if poses[grasp, 1, 1] > 0:
        poses = poses @ np.diag([-1.0, -1, 1, 1])
    return GripperMotion(
        times=np.arange(len(hand)) / FRAMES_PER_SECOND,
        poses=poses,
        openings=openings,
        widths=widths,
        object_poses=objects[first:],
        object_start=objects[0],
        object_heights=heights,
        grasp_frame=grasp,
        first_frame=first,
        grasp_width=holding_gap - 2 * FINGERTIP_DEPTH,
    )


def is_held(motion: GripperMotion) -> np.ndarray:
    """(frames,) True from when the object is about to leave the table."""
    return np.arange(len(motion.poses)) >= motion.grasp_frame


def as_states(motion: GripperMotion) -> np.ndarray:
    """(frames, 12) The pickup as the policy's states; see hdr/learn/state.py."""
    return make_states(
        Motion(motion.poses, motion.widths, motion.object_poses[:, :3, 3], motion.object_poses[:, :3, 2], is_held(motion))
    )
