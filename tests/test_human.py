import numpy as np
import pytest

from hdr.data.dexycb import DEXYCB, INDEX_TIP, MIDDLE_TIP, SOUP_CAN, THUMB_TIP, WRIST, Clip, clips_of, load_clip, model_points
from hdr.kinematics.transforms import invert
from hdr.retarget.hand_to_gripper import ROBOT_FROM_TABLE, SQUEEZE, grips, retarget
from hdr.retarget.replay import try_clip

WIDTH, HEIGHT = 0.067, 0.102


def can_points():
    angles = np.linspace(0, 2 * np.pi, 41)
    ring = np.column_stack([np.cos(angles) * WIDTH / 2, np.sin(angles) * WIDTH / 2])
    return np.vstack([np.column_stack([ring, np.full(len(ring), z)]) for z in (0, HEIGHT)])


def made_up_clip(gap=WIDTH + 0.008, table_height=0.004):
    """A hand reaches a standing can along the table's -y from above, closes, and lifts 20 cm."""
    frames = 74
    t = np.arange(frames)
    reach, close, lift = (np.clip((t - a) / (b - a), 0, 1) for a, b in ((5, 25), (25, 32), (34, 60)))
    can = np.tile(np.eye(4), (frames, 1, 1))
    can[:, :3, 3] = [0.54, 0.24, table_height]
    can[:, 2, 3] += 0.20 * lift
    middle = np.column_stack([np.full(frames, 0.54), 0.24 + 0.4 * (1 - reach), 0.075 + 0.15 * (1 - reach) + 0.20 * lift])
    half = (0.105 + close * (gap - 0.105)) / 2
    hand = np.repeat(middle[:, None], 21, axis=1)
    hand[:, THUMB_TIP, 0] -= half
    hand[:, [INDEX_TIP, MIDDLE_TIP], 0] += half[:, None]
    hand[:, WRIST] += [0, 0.02, 0.12]
    hand[:3] = np.nan
    return Clip("made up", hand, can)


def test_gripper_sits_between_the_thumb_and_fingers():
    clip = made_up_clip()
    motion = retarget(clip, can_points())
    assert motion.first_frame == 3
    # Holding frame: the gripper is centred on the can, with the jaws along the table's x axis
    grasp = motion.poses[motion.grasp_frame]
    np.testing.assert_allclose(grasp[:2, 3], motion.object_start[:2, 3], atol=0.003)
    np.testing.assert_allclose(np.abs(grasp[:3, 1]), np.abs(ROBOT_FROM_TABLE[:3, 0]), atol=1e-6)
    np.testing.assert_allclose(grasp[:3, 2], [0, 0, -1], atol=1e-9)
    np.testing.assert_allclose(np.linalg.det(motion.poses[:, :3, :3]), 1)


def test_jaws_start_open_and_end_squeezing():
    motion = retarget(made_up_clip(), can_points())
    assert motion.openings[0] == pytest.approx(0.08)
    assert motion.openings[-1] == pytest.approx(WIDTH - SQUEEZE, abs=1e-3)


def test_object_rests_on_our_table_whatever_the_marker_height():
    for table_height in (-0.005, 0.0, 0.004):
        motion = retarget(made_up_clip(table_height=table_height), can_points())
        assert motion.object_start[2, 3] == pytest.approx(HEIGHT / 2)


def test_copies_a_made_up_pickup():
    result = try_clip(made_up_clip(), can_points())
    assert result.lifted, result.how
    assert result.height == pytest.approx(0.20, abs=0.03)


def test_refuses_a_grasp_wider_than_the_jaws():
    result = try_clip(made_up_clip(gap=0.100), can_points())
    assert not result.lifted and "wide" in result.how


needs_dexycb = pytest.mark.skipif(not (DEXYCB / "calibration").exists(), reason="DexYCB is not on this computer")


@needs_dexycb
def test_every_real_can_starts_on_the_table_and_is_lifted():
    points = model_points()
    for folder in clips_of(SOUP_CAN):
        poses = load_clip(folder).object_pose
        lowest = (points @ poses[:, :3, :3].transpose(0, 2, 1) + poses[:, None, :3, 3])[:, :, 2].min(axis=1)
        assert abs(lowest[0]) < 0.01, folder.name
        assert lowest[-1] > 0.15, folder.name


@needs_dexycb
def test_table_marker_frame_is_a_proper_rotation():
    pose = load_clip(clips_of(SOUP_CAN)[0]).object_pose
    np.testing.assert_allclose(pose[0] @ invert(pose[0]), np.eye(4), atol=1e-6)


def test_a_grip_begins_when_the_fingers_touch_and_not_while_reaching():
    clip = made_up_clip()  # it closes from frame 25 to 32 and lifts from 34
    clip.hand[3:10, [INDEX_TIP, MIDDLE_TIP]] = clip.hand[3:10, [THUMB_TIP]] + [0.02, 0, 0]  # nearly closed, but far away
    side = np.vstack([can_points() * [1, 1, share] for share in np.linspace(0, 1, 20)])
    motion = retarget(clip, can_points())
    begins = np.argmax(grip := grips(clip, side, motion)) + motion.first_frame
    assert 25 < begins <= 32
    assert grip[begins - motion.first_frame :].all()
