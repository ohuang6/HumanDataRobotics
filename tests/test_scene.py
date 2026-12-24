import mujoco
import numpy as np
import pytest

from hdr.sim.scene import ARM_JOINTS, FINGER_OPEN, HOME_ARM_QPOS, ITEMS, build_model, reset


@pytest.fixture(scope="module")
def model():
    return build_model()


@pytest.fixture
def data(model):
    data = mujoco.MjData(model)
    reset(model, data)
    return data


def test_degrees_of_freedom(model):
    # 7 arm joints + 2 fingers + 6 for each free item
    assert model.nv == 7 + 2 + 6 * len(ITEMS)
    assert model.nu == 7 + 1


def test_home_points_gripper_down_over_the_table(data):
    tcp = data.site("tcp")
    assert 0.3 < tcp.xpos[0] < 0.7 and abs(tcp.xpos[1]) < 0.01 and tcp.xpos[2] > 0.3
    np.testing.assert_allclose(tcp.xmat.reshape(3, 3)[:, 2], [0, 0, -1], atol=1e-3)
    # Jaws open along the world's y axis
    np.testing.assert_allclose(tcp.xmat.reshape(3, 3)[:, 1], [0, -1, 0], atol=1e-3)


def test_nothing_overlaps_at_the_start(data):
    assert all(contact.dist > -1e-4 for contact in data.contact)


def test_scene_is_stable(model, data):
    start = {item.name: data.body(item.name).xpos.copy() for item in ITEMS}
    for _ in range(int(3 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    for name, position in start.items():
        assert np.linalg.norm(data.body(name).xpos - position) < 0.002, name
    arm = np.array([data.joint(name).qpos[0] for name in ARM_JOINTS])
    np.testing.assert_allclose(arm, HOME_ARM_QPOS, atol=np.radians(0.5))


def test_items_fit_in_the_gripper():
    for item in ITEMS:
        assert item.grip_width <= 2 * FINGER_OPEN - 0.01, item.name


@pytest.mark.parametrize("camera", ["third_person", "wrist"])
def test_cameras_see_every_item(model, data, camera):
    with mujoco.Renderer(model, height=240, width=320) as renderer:
        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, camera=camera)
        image = renderer.render()
    is_geom = image[..., 1] == mujoco.mjtObj.mjOBJ_GEOM
    seen = {model.body(model.geom_bodyid[g]).name for g in np.unique(image[..., 0][is_geom])}
    assert {item.name for item in ITEMS} <= seen
