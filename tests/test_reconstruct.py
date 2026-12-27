import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
from hdr.vision.fit_cylinder import cylinder_outline, hand_cover, track_cylinder  # noqa: E402
from hdr.vision.reconstruct import fill_gaps, pick_hand  # noqa: E402
from hdr.vision.triangulate import project, triangulate  # noqa: E402
from test_triangulate import FRONT, SIDE, K  # noqa: E402

RADIUS, HEIGHT, SHAPE = 0.0336, 0.1016, (480, 640)


def draw(centre, axis, camera):
    mask = np.zeros(SHAPE, dtype=np.uint8)
    outline = cylinder_outline(centre, axis, RADIUS, HEIGHT, K, camera)
    return cv2.fillConvexPoly(mask, outline.round().astype(np.int32), 1).astype(bool)


def tilted(angle):
    return np.array([np.sin(angle), 0.0, np.cos(angle)])


def degrees_off(found, true):
    return np.degrees(np.arccos(np.clip(np.abs((found * true).sum(axis=1)), 0, 1)))


@pytest.fixture
def lift():
    """A can that starts upright, then rises and tips over by 40 degrees."""
    t = np.linspace(0, 1, 12)
    return np.column_stack([0.05 * t, -0.03 * t, 0.05 + 0.12 * t]), np.array([tilted(0.7 * s) for s in t])


def test_two_outlines_give_the_cans_position_and_tilt(lift):
    masks = np.array([[draw(c, a, camera) for c, a in zip(*lift, strict=True)] for camera in (FRONT, SIDE)])
    centres, axes = track_cylinder(masks, None, RADIUS, HEIGHT, [K, K], [FRONT, SIDE])
    assert np.linalg.norm(centres - lift[0], axis=1).max() < 0.003
    assert degrees_off(axes, lift[1]).max() < 3


@pytest.mark.parametrize("axis", [[1.0, 0, 0], [0.7, 0.7, 0], [0, 0, 1.0]])
def test_finds_lying_and_standing_cans_without_a_hint(axis):
    axis = np.array(axis) / np.linalg.norm(axis)
    masks = [[draw(np.array([0.03, 0.02, 0.04]), axis, camera)] for camera in (FRONT, SIDE)]
    _, axes = track_cylinder(masks, None, RADIUS, HEIGHT, [K, K], [FRONT, SIDE])
    assert degrees_off(axes, axis[None])[0] < 3


def test_a_hand_in_front_of_the_can_does_not_pull_it_away(lift):
    hand = np.full((21, 2), np.nan)
    masks, hands = [], []
    for camera in (FRONT, SIDE):
        frames, joints = [], []
        for c, a in zip(*lift, strict=True):
            mask = draw(c, a, camera)
            middle = np.argwhere(mask).mean(axis=0)[::-1]
            hand = middle + [0, 18] + np.random.default_rng(0).uniform(-14, 14, size=(21, 2))  # covers the lower part
            frames.append(mask & ~hand_cover(hand, SHAPE))
            joints.append(hand)
        masks.append(frames)
        hands.append(joints)
    masks, hands = np.array(masks), np.array(hands)
    masks[:, 0] = [draw(lift[0][0], lift[1][0], camera) for camera in (FRONT, SIDE)]  # not touched yet
    hands[:, 0] = np.nan
    centres, axes = track_cylinder(masks, hands, RADIUS, HEIGHT, [K, K], [FRONT, SIDE])
    assert np.median(np.linalg.norm(centres - lift[0], axis=1)) < 0.006
    assert np.median(degrees_off(axes, lift[1])) < 8


def test_gaps_are_filled_but_the_ends_are_not():
    values = np.array([[np.nan], [1.0], [np.nan], [3.0], [np.nan]])
    np.testing.assert_allclose(fill_gaps(values), [[np.nan], [1], [2], [3], [np.nan]])


def test_picks_the_hand_both_cameras_agree_on_nearest_the_can():
    rng = np.random.default_rng(0)
    reaching = rng.normal(scale=0.03, size=(5, 21, 3)) + [0.05, 0, 0.05]
    other = rng.normal(scale=0.03, size=(5, 21, 3)) + [-0.2, 0.3, 0.1]
    found = np.array([[project(h, K, camera) for h in (reaching, other)] for camera in (FRONT, SIDE)]).swapaxes(1, 2)
    found[1] = found[1][:, ::-1]  # the second camera lists them the other way round
    found[0, 3, 0] = np.nan  # and once the first camera misses the reaching hand
    picked = pick_hand(found, np.zeros((5, 3)), [K, K], [FRONT, SIDE])
    seen = [0, 1, 2, 4]
    np.testing.assert_allclose(triangulate(picked, [K, K], [FRONT, SIDE])[0][seen], reaching[seen], atol=1e-6)
