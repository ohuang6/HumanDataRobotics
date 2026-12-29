import numpy as np
import pytest

from hdr.kinematics.panda import forward_kinematics
from hdr.kinematics.transforms import invert, make_transform, rot_x, rot_z
from hdr.learn.any_object import CLEARANCE, Start, from_surface, make_lesson, plan_to_start, ready_poses, try_pickup
from hdr.learn.state import BOX_STATE_SIZE, StatePolicy
from hdr.sim.scene import HOME_ARM_QPOS
from test_picked import SIZES, box_clip

FLAT = make_transform(position=(0.5, 0.0, 0.025))  # longest side along x, thinnest side up
ABOVE = make_transform(rot_x(np.pi), (0.45, 0.0, 0.25))
START = Start(ABOVE, FLAT, SIZES)


def seen(box, sizes=SIZES):
    return box[:3, 3], box[:3, 0], box[:3, 2], sizes


def test_distance_to_a_box():
    assert from_surface([0.5, 0, 0.03], FLAT, SIZES) == 0
    assert from_surface([0.5, 0, 0.15], FLAT, SIZES) == pytest.approx(0.10)
    assert from_surface([0.5 + 0.06 + 0.03, 0.045 + 0.04, 0.025], FLAT, SIZES) == pytest.approx(0.05)


@pytest.mark.parametrize("sign", [1, -1])  # a box has no front or back
def test_the_gripper_starts_at_the_same_place_seen_from_a_turned_box(sign):
    box = make_transform(rot_z(0.6), (0.1, 0.2, 0)) @ FLAT
    position, long_side, short_side, sizes = seen(box)
    pose = ready_poses([START], position, sign * long_side, short_side, sizes)[0]
    np.testing.assert_allclose(invert(box) @ pose, invert(FLAT) @ ABOVE, atol=1e-9)


def test_the_start_of_the_most_similar_box_comes_first():
    other = Start(ABOVE @ make_transform(position=(0, 0, -0.05)), FLAT, SIZES * 2)
    np.testing.assert_allclose(ready_poses([other, START], *seen(FLAT))[0], ABOVE, atol=1e-9)


def test_the_path_ends_at_the_start_and_stays_clear_of_the_box():
    path = plan_to_start(HOME_ARM_QPOS, [START], *seen(FLAT))
    np.testing.assert_allclose(forward_kinematics(path[-1]), ABOVE, atol=2e-3)
    assert min(from_surface(forward_kinematics(q)[:3, 3], FLAT, SIZES) for q in path) > CLEARANCE
    assert plan_to_start(HOME_ARM_QPOS, [], *seen(FLAT)) is None


def test_lesson_starts_with_the_box_on_the_table():
    lesson = make_lesson(box_clip(), SIZES)
    assert lesson.start.box[2, 3] == pytest.approx(SIZES[0] / 2, abs=1e-3)
    assert lesson.motion.sizes is not None
    assert lesson.motion.grips is None


def test_there_is_a_lesson_in_a_pickup_the_robot_cannot_copy():
    assert make_lesson(box_clip(), SIZES).copied
    wide = make_lesson(box_clip(), np.array([0.2, 0.15, 0.12]))
    assert not wide.copied and len(wide.motion.grippers) == len(wide.motion.held)


def test_a_lesson_with_points_says_when_the_person_grips():
    corners = np.array(np.meshgrid(*[np.linspace(-s / 2, s / 2, 9) for s in SIZES])).reshape(3, -1).T
    motion = make_lesson(box_clip(), SIZES, corners).motion
    assert len(motion.grips) == len(motion.held)
    assert not motion.grips[0] and motion.grips[motion.held].all()


def test_an_untrained_policy_misses(monkeypatch):
    monkeypatch.setattr("hdr.learn.any_object.TIME_LIMIT", 2.0)
    assert try_pickup(StatePolicy(size=BOX_STATE_SIZE).eval(), [], START, 0) == "missed"
