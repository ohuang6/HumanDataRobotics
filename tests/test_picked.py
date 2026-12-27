import numpy as np
import pytest

from hdr.data.dexycb import Clip
from hdr.kinematics.transforms import make_transform, vector_to_rotation
from hdr.learn.state import BOX_STATE_SIZE, Motion, make_states, nudged
from hdr.retarget.hand_to_gripper import MAX_OPENING, as_states, retarget
from hdr.retarget.replay import try_clip
from hdr.vision.fit_box import Box
from hdr.vision.picked import box_points, box_pose, every_frame
from test_human import made_up_clip

SIZES = np.array([0.12, 0.09, 0.05])


def box_clip(sizes=SIZES) -> Clip:
    """The made-up hand picks up a box standing on its smallest side, across its thinnest one."""
    clip = made_up_clip(gap=sizes[2] + 0.008)
    # Longest side up, thinnest side along the line between thumb and fingers
    stand = make_transform(np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=float), (0, 0, sizes[0] / 2))
    return Clip("made up box", clip.hand, clip.object_pose @ stand)


def test_robot_lifts_a_box_it_can_grip():
    result = try_clip(box_clip(), box_points(SIZES), SIZES)
    assert result.lifted, result.how
    motion = result.motion
    assert (motion.openings[: motion.grasp_frame] == MAX_OPENING).all()
    assert motion.widths[-1] == pytest.approx(SIZES[2], abs=0.002)


def test_a_box_wider_than_the_jaws_is_refused():
    sizes = np.array([0.12, 0.11, 0.10])
    result = try_clip(box_clip(sizes), box_points(sizes), sizes)
    assert not result.lifted and result.how.startswith("held where it is 100 mm")


def test_state_has_the_boxs_sizes_and_short_side():
    states = as_states(retarget(box_clip(), box_points(SIZES), sizes=SIZES))
    assert states.shape[1] == BOX_STATE_SIZE
    np.testing.assert_allclose(states[:, 15:], np.tile(SIZES, (len(states), 1)))
    np.testing.assert_allclose(states[-1, 12:15], [0, 1, 0], atol=1e-6)  # the jaws open along y
    np.testing.assert_allclose(np.abs(states[-1, 3:6]), [0, 0, 1], atol=1e-6)  # the long side is up


def test_nudged_copies_vary_the_sizes_a_little():
    poses = np.tile(make_transform(position=(0.5, 0, 0.3)), (200, 1, 1))
    motion = Motion(poses, np.full(200, 0.08), np.tile([0.5, 0, 0.05], (200, 1)), np.tile([1.0, 0, 0], (200, 1)), None,
                    np.tile([0, 0, 1.0], (200, 1)), SIZES)
    sizes = nudged(motion, 6, np.random.default_rng(0))[0][:, 15:]
    np.testing.assert_allclose(sizes.mean(axis=0), SIZES, atol=0.002)
    np.testing.assert_allclose(sizes.std(axis=0), 0.005, atol=0.001)
    assert (make_states(motion)[:, 15:] == SIZES).all()


def test_frames_in_between_are_filled_in():
    turned = make_transform(vector_to_rotation(np.array([0, 0, 0.4])), (0.2, 0, 0))
    motions = every_frame(np.array([0, 10, 12]), np.array([np.eye(4), np.eye(4), turned]), 14)
    np.testing.assert_allclose(motions[7], np.eye(4), atol=1e-12)
    np.testing.assert_allclose(motions[11], make_transform(vector_to_rotation(np.array([0, 0, 0.2])), (0.1, 0, 0)), atol=1e-9)
    np.testing.assert_allclose(motions[13], turned, atol=1e-9)


def test_box_pose_is_a_proper_rotation():
    axes = np.array([[0, 0, 1], [1, 0, 0], [0, -1, 0]], dtype=float)
    pose = box_pose(Box(np.zeros(3), axes, SIZES))
    assert np.linalg.det(pose[:3, :3]) == pytest.approx(1)
    np.testing.assert_allclose(pose[:3, [0, 2]], axes[:, [0, 2]])
