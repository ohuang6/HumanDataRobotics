import mujoco
import numpy as np
import pytest

from hdr.kinematics.panda import forward_kinematics
from hdr.kinematics.transforms import make_transform, rot_z
from hdr.learn.any_object import _Scene
from hdr.retarget.hand_to_gripper import box_item
from hdr.retarget.replay import build_scene, start_replay
from hdr.sim.scene import HOME_ARM_QPOS
from hdr.vision.live import GRIPPER_FROM_CAMERA
from hdr.vision.look_around import SIDES, BoxFinder, find_something, plan_look, without_shadow
from hdr.vision.triangulate import project

SIZES = np.array([0.12, 0.08, 0.05])
POSE = make_transform(rot_z(0.5), (0.48, 0.06, 0.025))


@pytest.fixture
def scene():
    scene = _Scene(POSE, box_item(SIZES))
    model, data = build_scene(scene)
    start_replay(model, data, scene)
    return model, data


def orange_or_dark(images, point, matrices, places):
    """Stands in for SAM: the orange box and the shadows around it, as SAM sometimes gives."""
    result = []
    for image, matrix, place in zip(images, matrices, places, strict=True):
        u, v = project(point[None], matrix, place)[0].astype(int)
        near = np.zeros(image.shape[:2], dtype=bool)
        near[v - 90 : v + 90, u - 90 : u + 90] = True
        red, blue = image[..., 0].astype(int), image[..., 2].astype(int)
        result.append(near & ((blue < 0.45 * red) | (image.max(axis=-1) < 100)))
    return result


def test_finds_the_thing_on_the_table_from_home(scene):
    model, data = scene
    _, depth, gripper, _ = BoxFinder(model, depth_noise=0.01).read_sensors(data)
    surface = find_something(depth, gripper @ GRIPPER_FROM_CAMERA)
    np.testing.assert_allclose(np.median(surface, axis=0)[:2], POSE[:2, 3], atol=0.01)
    assert surface[:, 2].max() == pytest.approx(SIZES[2], abs=0.01)


def test_an_empty_table_has_nothing_on_it(scene):
    model, data = scene
    data.joint("box_free").qpos[:3] = [0, 0, -5]
    mujoco.mj_forward(model, data)
    _, depth, gripper, _ = BoxFinder(model, depth_noise=0.01).read_sensors(data)
    with pytest.raises(ValueError, match="nothing"):
        find_something(depth, gripper @ GRIPPER_FROM_CAMERA)


@pytest.mark.parametrize("side", SIDES)
def test_the_camera_ends_up_looking_at_the_point(side):
    point = np.array([0.5, 0.05, 0.03])
    camera = forward_kinematics(plan_look(HOME_ARM_QPOS, point, side, 0.35)[-1]) @ GRIPPER_FROM_CAMERA
    ahead = camera[:3, :3].T @ (point - camera[:3, 3])
    np.testing.assert_allclose(ahead, [0, 0, 0.35], atol=0.005)


def test_what_lies_flat_on_the_table_is_dropped(scene):
    model, data = scene
    _, depth, gripper, _ = BoxFinder(model, depth_noise=0.01).read_sensors(data)
    camera = gripper @ GRIPPER_FROM_CAMERA
    outline = np.zeros(depth.shape, dtype=bool)
    outline[60:220, 180:460] = True  # the box and plenty of table around it
    left = without_shadow(outline, depth, camera)
    assert 0 < left.sum() < 0.3 * outline.sum()
    without_shadow(np.ones(depth.shape, dtype=bool), depth, camera)  # the robot's own fingers do not upset it


def test_wraps_the_box_from_its_own_pictures_only(scene, monkeypatch):
    monkeypatch.setattr("hdr.vision.grabbed_object.outline_grabbed", orange_or_dark)
    model, data = scene
    finder = BoxFinder(model, depth_noise=0.01)
    box = finder.look_around(data, lambda: mujoco.mj_step(model, data))
    np.testing.assert_allclose(box.centre, POSE[:3, 3], atol=0.004)
    np.testing.assert_allclose(box.sizes, SIZES, atol=0.008)
    assert abs(box.axes[:, 0] @ POSE[:3, 0]) > np.cos(np.radians(3))
    np.testing.assert_allclose(data.ctrl[:7], HOME_ARM_QPOS, atol=0.01)  # back where it started

    # Moving the real box must not change the answer: the finder does not know the simulator's
    before = finder(data)
    data.joint("box_free").qpos[:2] += 0.1
    mujoco.mj_forward(model, data)
    for old, new in zip(before, finder(data), strict=True):
        np.testing.assert_allclose(old, new, atol=1e-9)
