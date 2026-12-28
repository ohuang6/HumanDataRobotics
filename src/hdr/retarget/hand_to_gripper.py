"""Turn a human pickup into a gripper motion the robot can follow.

The thumb becomes one finger of the gripper, and the index and middle fingers together become
the other. The jaws open along the line between them.
"""

from dataclasses import dataclass

import numpy as np

from hdr.data.dexycb import FRAMES_PER_SECOND, INDEX_TIP, MIDDLE_TIP, THUMB_TIP, WRIST, Clip
from hdr.kinematics.transforms import make_transform
from hdr.learn.state import SQUEEZE, Motion, make_states
from hdr.sim.scene import ALL_ITEMS, BOX, FINGER_OPEN, Item, Shape

MAX_OPENING = 2 * FINGER_OPEN
CAN = next(item for item in ALL_ITEMS if item.name == "can")
DENSITY = 400.0  # kg per cubic metre of box, a guess: videos do not show weight
LIGHTEST, HEAVIEST = 0.05, 0.5  # kg
FINGERTIP_DEPTH = 0.004  # metres from a labelled fingertip to the skin, roughly
SMOOTHING = 2.0  # frames; evens out small jumps in the hand labels
TOUCHING = 0.01  # metres; how much further from the object than usual while holding still counts as touching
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
    item: Item = CAN  # what to put in the simulator
    sizes: np.ndarray | None = None  # the box's side lengths, longest first; None for the can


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


def box_item(sizes) -> Item:
    """A plain box to stand in for an object, with its middle as the origin."""
    mass = float(np.clip(np.prod(sizes) * DENSITY, LIGHTEST, HEAVIEST))
    shape = Shape(BOX, tuple(np.asarray(sizes) / 2), 0.0, (0.85, 0.55, 0.25))
    return Item("box", mass, (0.5, 0.0), (shape,), float(min(sizes)))


def retarget(clip: Clip, points: np.ndarray, point_down: bool = True, sizes=None) -> GripperMotion:
    """`points` is the object's surface, or the corners of its box, in the object's own frame. With `point_down` the gripper always reaches
    straight down, as it did in version 1. Otherwise it reaches the way the hand did. For any object but
    the can, `sizes` gives the side lengths of its box."""
    centre = (points.min(0) + points.max(0)) / 2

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
    low = np.flatnonzero(heights[: np.argmax(heights) + 1] <= LIFTED)
    if len(low) == 0:
        raise ValueError(f"{clip.name}: the hand is not seen before the object moves")
    grasp = int(low[-1])
    if sizes is None:
        width = np.ptp(points, axis=0)[:2].mean()  # people hold the can around its side
    else:  # the jaws close across the side that lies most along the line between them
        width = np.asarray(sizes)[np.abs(objects[first + grasp, :3, :3].T @ jaw_line[grasp]).argmax()]
    holding_gap = np.median(gap[grasp + 5 :])
    widths = np.clip(gap - holding_gap + width, 0, MAX_OPENING)
    grasp_width = holding_gap - 2 * FINGERTIP_DEPTH
    if sizes is not None:
        # Fingers bend around an object on the way in. Stiff jaws would hit it, so they stay open
        widths[:grasp] = MAX_OPENING
        grasp_width = width  # how far the hand opened does not matter, only how wide the object is there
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
        grasp_width=grasp_width,
        item=CAN if sizes is None else box_item(sizes),
        sizes=sizes,
    )


def grips(clip: Clip, cloud: np.ndarray, motion: GripperMotion) -> np.ndarray:
    """(frames,) True from when the thumb and a finger both touch the object, if it is then lifted.

    `cloud` is points on the object, in its own frame. The tracked fingertips are inside the fingers and not
    exact, so touching means about as close as while holding. How far apart the fingers are says little: a
    relaxed hand can be more closed before it reaches than while it holds something.
    """
    hand, objects = clip.hand[motion.first_frame :], clip.object_pose[motion.first_frame :]
    tips = np.stack([smooth(hand[:, tip], SMOOTHING) for tip in (THUMB_TIP, INDEX_TIP, MIDDLE_TIP)], axis=1)
    seen_from_object = np.einsum("nji,nkj->nki", objects[:, :3, :3], tips - objects[:, None, :3, 3])
    away = np.array([[np.linalg.norm(cloud - tip, axis=1).min() for tip in frame] for frame in seen_from_object])
    away = np.maximum(away[:, 0], away[:, 1:].min(axis=1))
    held = motion.grasp_frame
    apart = np.flatnonzero(away[: held + 1] > np.median(away[held:]) + TOUCHING)
    return np.arange(len(hand)) > (min(apart[-1], held - 1) if len(apart) else -1)


def is_held(motion: GripperMotion) -> np.ndarray:
    """(frames,) True from when the object is about to leave the table."""
    return np.arange(len(motion.poses)) >= motion.grasp_frame


def as_demo(motion: GripperMotion, poses: np.ndarray | None = None) -> Motion:
    """The pickup as a demo to learn from. `poses` replaces the gripper's, if the robot swapped its jaws."""
    poses, objects = motion.poses if poses is None else poses, motion.object_poses
    if motion.sizes is None:
        return Motion(poses, motion.widths, objects[:, :3, 3], objects[:, :3, 2], is_held(motion))
    return Motion(poses, motion.widths, objects[:, :3, 3], objects[:, :3, 0], is_held(motion), objects[:, :3, 2], motion.sizes)


def as_states(motion: GripperMotion) -> np.ndarray:
    """(frames, 12), or (frames, 18) for a box. The pickup as the policy's states; see hdr/learn/state.py."""
    return make_states(as_demo(motion))
