import cv2
import numpy as np
import pytest

from hdr.data.dexycb import INDEX_TIP, MIDDLE_TIP, THUMB_TIP
from hdr.kinematics.transforms import make_transform
from hdr.vision.find_grab import find_grab, scene_middle
from hdr.vision.grabbed_object import agree, part_changed
from hdr.vision.triangulate import project

MATRIX = np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1]])
CAN = np.array([0.5, 0.2, 0.05])


def hand(heights, gaps):
    """A hand above one spot, with the given height and gap at every frame."""
    joints = np.zeros((len(heights), 21, 3))
    joints[:] = CAN
    joints[:, :, 2] = np.asarray(heights)[:, None]
    joints[:, THUMB_TIP, 0] -= np.asarray(gaps) / 2
    joints[:, [INDEX_TIP, MIDDLE_TIP], 0] += np.asarray(gaps)[:, None] / 2
    return joints


def ramp(*stops):
    return np.concatenate([np.linspace(a, b, 15) for a, b in zip(stops, stops[1:], strict=False)])


REACH_AND_LIFT = ramp(0.30, 0.05, 0.05, 0.30)
CLOSING = ramp(0.10, 0.10, 0.07, 0.07)


def test_finds_the_grab_just_before_the_lift():
    grab = find_grab(hand(REACH_AND_LIFT, CLOSING))
    assert 26 <= grab.frame <= 32 and grab.lifted > grab.frame  # the lift starts at frame 30
    np.testing.assert_allclose(grab.point, CAN, atol=0.016)
    assert grab.gap == pytest.approx(0.07, abs=0.003)


def test_raising_a_resting_hand_is_not_the_grab():
    heights = np.concatenate([ramp(0.02, 0.02, 0.20, 0.20), REACH_AND_LIFT])
    grab = find_grab(hand(heights, np.full(len(heights), 0.07)))
    assert 45 + 26 <= grab.frame <= 45 + 32


def test_tall_things_are_grabbed_high_up():
    heights = ramp(0.08, 0.21, 0.18, 0.18, 0.45)
    assert 40 <= find_grab(hand(heights, np.full(len(heights), 0.05))).frame <= 47


def test_a_hand_that_lifts_nothing():
    assert find_grab(hand(ramp(0.30, 0.10, 0.10), ramp(0.1, 0.1, 0.1))) is None
    assert find_grab(np.full((60, 21, 3), np.nan)) is None


def test_one_bad_frame_does_not_matter():
    joints = hand(REACH_AND_LIFT, CLOSING)
    joints[10, :, 2] = -0.5
    assert 26 <= find_grab(joints).frame <= 32


def cameras():
    places = []
    for angle in (0.3, 1.7, 3.0):
        eye = CAN + 0.8 * np.array([np.cos(angle) * 0.8, np.sin(angle) * 0.8, 0.6])
        z = (CAN - eye) / np.linalg.norm(CAN - eye)
        x = np.cross(z, [0, 0, 1.0])
        x /= np.linalg.norm(x)
        places.append(make_transform(np.column_stack([x, np.cross(z, x), z]), eye))
    return [MATRIX] * 3, places


def outline(place, centre, size):
    """What a camera sees of an upright box."""
    corners = np.array([[a, b, c] for a in (-0.5, 0.5) for b in (-0.5, 0.5) for c in (-0.5, 0.5)]) * size + centre
    hull = cv2.convexHull(np.round(project(corners, MATRIX, place)).astype(np.int32))
    return cv2.fillConvexPoly(np.zeros((480, 640), np.uint8), hull, 1).astype(bool)


def test_cameras_look_at_the_middle():
    np.testing.assert_allclose(scene_middle(cameras()[1]), CAN, atol=1e-9)


def test_cameras_agree_on_the_whole_object():
    # One camera likes the label best, one a neighbour, one the whole table
    matrices, places = cameras()
    whole = [outline(place, CAN, [0.07, 0.07, 0.10]) for place in places]
    wrong = [
        outline(places[0], CAN + [0, 0, 0.02], [0.03, 0.03, 0.03]),
        outline(places[1], CAN + [0.15, 0, 0], [0.07, 0.07, 0.10]),
        np.ones((480, 640), bool),
    ]
    picked = agree([[(bad, 0.9), (good, 0.8)] for bad, good in zip(wrong, whole, strict=True)], CAN, matrices, places)
    for mask, truth in zip(picked, whole, strict=True):
        assert (mask == truth).all()


def test_no_agreement_when_a_camera_sees_nothing():
    matrices, places = cameras()
    assert agree([[], [], []], CAN, matrices, places) is None


def test_part_changed():
    before = np.full((20, 20, 3), 100, np.uint8)
    after = before.copy()
    after[:10] = 200
    after[10:] = 110  # a shadow does not count
    assert part_changed(before, after, np.ones((20, 20), bool)) == pytest.approx(0.5)
