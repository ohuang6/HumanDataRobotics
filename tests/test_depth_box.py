import mujoco
import numpy as np
import pytest

from hdr.kinematics.transforms import make_transform, rot_z
from hdr.learn.any_object import _Scene
from hdr.retarget.hand_to_gripper import box_item
from hdr.retarget.replay import build_scene, start_replay
from hdr.sim.scene import show_fixed_camera
from hdr.vision.depth_box import CLOUD_POINTS, BoxFinder

SIZES = np.array([0.12, 0.08, 0.05])
POSE = make_transform(rot_z(0.5), (0.48, 0.06, 0.025))


@pytest.fixture
def scene():
    scene = _Scene(POSE, box_item(SIZES))
    model, data = build_scene(scene)
    start_replay(model, data, scene)
    return model, data


def test_wraps_the_box_from_one_noisy_depth_picture(scene):
    model, data = scene
    centre, long_side, short_side, sizes = BoxFinder(model, depth_noise=0.01)(data)
    np.testing.assert_allclose(centre, POSE[:3, 3], atol=0.006)
    np.testing.assert_allclose(sizes, SIZES, atol=0.01)
    assert abs(long_side @ POSE[:3, 0]) > np.cos(np.radians(4))
    assert abs(short_side[2]) == pytest.approx(1)


def test_does_not_know_the_simulators_answer(scene):
    model, data = scene
    finder = BoxFinder(model, depth_noise=0.01)
    before = finder(data)
    data.joint("box_free").qpos[:2] += 0.1  # nothing it senses has changed: it only looks from home
    mujoco.mj_forward(model, data)
    for old, new in zip(before, finder(data), strict=True):
        np.testing.assert_allclose(old, new, atol=1e-9)


def test_an_empty_table_has_nothing_on_it(scene):
    model, data = scene
    data.joint("box_free").qpos[:3] = [0, 0, -5]
    mujoco.mj_forward(model, data)
    with pytest.raises(ValueError, match="too few points"):
        BoxFinder(model, depth_noise=0.01)(data)


def test_the_points_lie_on_the_object_and_stay_there(scene):
    model, data = scene
    finder = BoxFinder(model, depth_noise=0.01)
    points = finder.cloud(data)
    inside = np.abs((points - POSE[:3, 3]) @ POSE[:3, :3]) - SIZES / 2
    assert len(points) == CLOUD_POINTS and np.quantile(inside.max(axis=1), 0.95) < 0.006
    np.testing.assert_allclose(finder.cloud(data), points, atol=1e-9)


def test_the_fixed_camera_shows_the_far_side_too(scene):
    """And its points land in the same place, although it stands somewhere else."""
    model, data = scene
    far = POSE[:3, 3] + POSE[:3, 0] * SIZES[0] / 2  # the end that faces away from the robot, half-way up
    nearby = {}
    for fixed in (False, True):
        points = BoxFinder(model, depth_noise=0.01, fixed_camera=fixed).cloud(data)
        inside = np.abs((points - POSE[:3, 3]) @ POSE[:3, :3]) - SIZES / 2
        assert np.quantile(inside.max(axis=1), 0.95) < 0.007
        nearby[fixed] = np.linalg.norm(points - far, axis=1).min()
    assert nearby[True] < 0.008 < nearby[False]


def test_drawing_the_cameras_does_not_change_what_they_see(scene):
    model, data = scene
    hidden = BoxFinder(model, depth_noise=0.01, fixed_camera=True).cloud(data)
    show_fixed_camera(model)
    np.testing.assert_array_equal(BoxFinder(model, depth_noise=0.01, fixed_camera=True).cloud(data), hidden)
