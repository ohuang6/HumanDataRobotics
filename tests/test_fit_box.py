import cv2
import numpy as np
import pytest

from hdr.kinematics.transforms import invert, make_transform, rot_z
from hdr.vision.fit_box import CORNERS, box_from_outlines, box_from_points, smooth_depth

SIZES = np.array([0.17, 0.09, 0.05])  # a carton lying on its side
CENTRE = np.array([0.5, 0.1, 0.025])
TURN = 0.6
MATRIX = np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1]])


def carton(rng, count=6000):
    """Points on its top and sides."""
    points = rng.uniform(-0.5, 0.5, (count, 3))
    side = rng.integers(0, 5, count)
    points[side == 0, 2] = 0.5
    for k in range(1, 5):
        points[side == k, (k - 1) // 2] = 0.5 * (-1) ** k
    return (points * SIZES) @ rot_z(TURN).T + CENTRE


def check(box, millimetres, degrees):
    np.testing.assert_allclose(box.centre, CENTRE, atol=millimetres / 1000)
    np.testing.assert_allclose(box.sizes, SIZES, atol=2 * millimetres / 1000)
    assert np.degrees(np.arccos(np.clip(np.abs((box.axes * rot_z(TURN)).sum(0)), 0, 1))).max() < degrees


def test_box_around_points():
    check(box_from_points(carton(np.random.default_rng(0))), 3, 2)


@pytest.mark.parametrize("bad", ["one far point", "strays everywhere", "a clump next to it", "the table"])
def test_bad_points_do_not_twist_the_box(bad):
    rng = np.random.default_rng(1)
    extra = {
        "one far point": np.array([[0.9, -0.4, 0.6]]),
        "strays everywhere": rng.uniform([0.2, -0.3, 0], [0.8, 0.5, 0.6], (300, 3)),
        "a clump next to it": rng.normal([0.7, -0.1, 0.1], 0.01, (800, 3)),
        "the table": np.column_stack([rng.uniform([0.35, -0.05], [0.65, 0.25], (3000, 2)), rng.normal(0, 0.001, 3000)]),
    }[bad]
    check(box_from_points(np.concatenate([carton(rng), extra])), 3, 2)


def test_too_few_points_is_an_error():
    with pytest.raises(ValueError, match="too few"):
        box_from_points(np.full((5, 3), 0.1))


def test_smoothing_drops_pixels_that_read_the_background():
    mask = np.zeros((40, 40), bool)
    mask[10:30, 10:30] = True
    depth = np.full((40, 40), 0.5)
    depth[15, 15] = 1.2
    smooth, good = smooth_depth(depth, mask)
    assert not good[15, 15] and good[20, 20]
    np.testing.assert_allclose(smooth[good], 0.5)


def views(count=3, solid=CORNERS):
    masks, places = [], []
    for angle in np.linspace(0, 1.4 * np.pi, count):
        eye = CENTRE + 0.8 * np.array([np.cos(angle) * 0.8, np.sin(angle) * 0.8, 0.6])
        z = (CENTRE - eye) / np.linalg.norm(CENTRE - eye)
        x = np.cross(z, [0, 0, 1.0])
        x /= np.linalg.norm(x)
        places.append(make_transform(np.column_stack([x, np.cross(z, x), z]), eye))
        points = (solid * SIZES) @ rot_z(TURN).T + CENTRE
        seen = (points @ invert(places[-1])[:3, :3].T + invert(places[-1])[:3, 3]) @ MATRIX.T
        hull = cv2.convexHull(np.round(seen[:, :2] / seen[:, 2:]).astype(np.int32))
        masks.append(cv2.fillConvexPoly(np.zeros((480, 640), np.uint8), hull, 1).astype(bool))
    return masks, [MATRIX] * count, places


def test_box_from_outlines():
    check(box_from_outlines(*views()), 3, 3)


def test_a_round_object_does_not_stick_out_much():
    around = np.linspace(0, 2 * np.pi, 40)
    can = np.concatenate([np.column_stack([np.cos(around) / 2, np.sin(around) / 2, np.full(40, end)]) for end in (-0.5, 0.5)])
    box = box_from_outlines(*views(solid=can))
    assert (box.sizes > SIZES - 0.012).all()
    np.testing.assert_allclose(box.centre, CENTRE, atol=0.004)


def test_a_camera_following_the_wrong_thing_is_outvoted():
    masks, matrices, places = views(count=4)
    masks[2] = np.roll(masks[2], (40, 120), (0, 1))
    check(box_from_outlines(masks, matrices, places), 3, 3)
