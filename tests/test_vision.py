import numpy as np
import pytest

from hdr.data.dexycb import DEXYCB, SOUP_CAN, camera_matrix, clips_of, hand_labels

pytest.importorskip("mediapipe")
from hdr.vision.hand_tracking import place_in_front_of_camera  # noqa: E402

K = np.array([[617.0, 0, 309], [0, 616, 249], [0, 0, 1]])


def to_pixels(points, matrix):
    projected = points @ matrix.T
    return projected[:, :2] / projected[:, 2:]


def test_placing_a_perfect_shape_recovers_where_it_was():
    shape = np.random.default_rng(0).normal(scale=0.04, size=(21, 3))
    true = shape + [0.1, -0.05, 0.9]
    np.testing.assert_allclose(place_in_front_of_camera(shape, to_pixels(true, K), K), true, atol=1e-9)


def test_a_hand_assumed_too_small_is_placed_too_close():
    # Why distance is hard: a 10% error in hand size becomes a 10% error in distance
    shape = np.random.default_rng(0).normal(scale=0.04, size=(21, 3))
    true = shape + [0, 0, 1.0]
    placed = place_in_front_of_camera(0.9 * shape, to_pixels(true, K), K)
    assert placed.mean(axis=0)[2] == pytest.approx(0.9 * true.mean(axis=0)[2], rel=1e-6)


@pytest.mark.skipif(not (DEXYCB / "calibration").exists(), reason="DexYCB is not on this computer")
def test_labels_and_camera_matrix_agree():
    joints, pixels = hand_labels(clips_of(SOUP_CAN)[0], "836212060125")
    seen = ~np.isnan(joints[:, 0, 0])
    assert seen.sum() > 50
    np.testing.assert_allclose(to_pixels(joints[seen][30], camera_matrix("836212060125")), pixels[seen][30], atol=0.5)
