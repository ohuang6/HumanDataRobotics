import numpy as np
import pytest

from hdr.data.dexycb import DEXYCB, SOUP_CAN, camera_matrix, camera_poses, clips_of, hand_labels, load_clip
from hdr.kinematics.transforms import make_transform
from hdr.vision.triangulate import project, triangulate, triangulate_by_vote

K = np.array([[617.0, 0, 309], [0, 616, 249], [0, 0, 1]])


def looking_at_origin(position):
    """A camera's pose: z towards the origin, y roughly down."""
    z = -np.asarray(position, dtype=float) / np.linalg.norm(position)
    x = np.cross([0, 0, -1.0], z)
    x /= np.linalg.norm(x)
    return make_transform(np.column_stack([x, np.cross(z, x), z]), position)


FRONT, SIDE, NEAR_FRONT = (looking_at_origin(p) for p in ([0.9, 0, 0.5], [0, 0.9, 0.5], [0.89, 0.12, 0.5]))
OTHER = looking_at_origin([-0.5, -0.6, 0.6])
HAND = np.random.default_rng(0).normal(scale=0.05, size=(30, 21, 3))  # frames, joints, xyz


def see(cameras, noise=0.0):
    pixels = np.array([project(HAND, K, camera) for camera in cameras])
    return pixels + np.random.default_rng(1).normal(scale=noise, size=pixels.shape)


def typical_error(cameras, noise):
    points, _ = triangulate(see(cameras, noise), [K, K], cameras)
    return np.median(np.linalg.norm(points - HAND, axis=-1))


def test_a_camera_sees_what_it_points_at_in_the_middle():
    np.testing.assert_allclose(project(np.zeros(3), K, FRONT), [309, 249], atol=1e-9)


def test_two_perfect_views_recover_the_hand():
    points, miss = triangulate(see([FRONT, SIDE]), [K, K], [FRONT, SIDE])
    np.testing.assert_allclose(points, HAND, atol=1e-9)
    assert miss.max() < 1e-6


def test_cameras_should_look_from_different_sides():
    assert 2 * typical_error([FRONT, SIDE], 4.0) < typical_error([FRONT, NEAR_FRONT], 4.0)


def test_disagreeing_cameras_are_noticed():
    pixels = see([FRONT, SIDE])
    pixels[1, 5, 8, 1] += 60  # one camera puts one fingertip in the wrong place
    _, miss = triangulate(pixels, [K, K], [FRONT, SIDE])
    assert miss[5, 8] > 15 and np.delete(miss.ravel(), 5 * 21 + 8).max() < 1e-6


def test_a_hand_one_camera_missed_is_nan():
    pixels = see([FRONT, SIDE])
    pixels[0, 3] = np.nan
    points, miss = triangulate(pixels, [K, K], [FRONT, SIDE])
    assert np.isnan(points[3]).all() and np.isnan(miss[3]).all() and np.isfinite(np.delete(points, 3, 0)).all()


@pytest.mark.skipif(not (DEXYCB / "calibration").exists(), reason="DexYCB is not on this computer")
def test_labelled_pixels_from_two_real_cameras_give_the_labelled_hand():
    folder, cameras = clips_of(SOUP_CAN)[0], ["836212060125", "932122062010"]
    pixels = [hand_labels(folder, camera)[1] for camera in cameras]
    poses = camera_poses(folder)
    points, _ = triangulate(pixels, [camera_matrix(c) for c in cameras], [poses[c] for c in cameras])
    assert np.nanmax(np.linalg.norm(points - load_clip(folder).hand, axis=-1)) < 0.002


def test_a_third_camera_outvotes_a_wrong_one():
    pixels = see([FRONT, SIDE, OTHER])
    pixels[1, 5, 8] += [0, 60]
    pixels[2, 6] = np.nan  # and a camera that saw nothing is left out
    points, _ = triangulate_by_vote(pixels, [K] * 3, [FRONT, SIDE, OTHER])
    np.testing.assert_allclose(points, HAND, atol=1e-6)
