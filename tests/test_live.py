from dataclasses import replace

import mujoco
import numpy as np
import pytest

pytest.importorskip("cv2")
from hdr.kinematics.transforms import invert, make_transform, rot_x, rot_y  # noqa: E402
from hdr.sim.scene import ALL_ITEMS, build_model, reset  # noqa: E402
from hdr.sim.sensors import camera_readings  # noqa: E402
from hdr.vision.live import (  # noqa: E402
    GRIPPER_FROM_CAMERA,
    HEIGHT,
    WIDTH,
    CanFinder,
    distance_to_surface,
    point_cloud,
)

RADIUS, LENGTH = 0.0336, 0.1016
CAN = next(item for item in ALL_ITEMS if item.name == "can")


class Scene:
    """The robot at home with one can, and a perfect answer to "which pixels are the can?"."""

    def __init__(self):
        self.model = build_model((replace(CAN, xy=(0.5, 0.0)),))
        self.data = mujoco.MjData(self.model)
        reset(self.model, self.data)
        self.renderer = mujoco.Renderer(self.model, HEIGHT, WIDTH)
        self.can = [i for i in range(self.model.ngeom) if self.model.geom(i).name.startswith("can_")]

    def lay_can(self, position, rotation):
        quaternion = np.zeros(4)
        mujoco.mju_mat2Quat(quaternion, np.asarray(rotation, dtype=float).ravel())
        self.data.joint("can_free").qpos[:] = [*(position - rotation[:, 2] * LENGTH / 2), *quaternion]
        mujoco.mj_forward(self.model, self.data)

    def true_mask(self, _image=None):
        self.renderer.enable_segmentation_rendering()
        self.renderer.update_scene(self.data, "wrist")
        seen = self.renderer.render()
        self.renderer.disable_segmentation_rendering()
        return np.isin(seen[..., 0], self.can) & (seen[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))


@pytest.fixture(scope="module")
def scene():
    return Scene()


def test_camera_is_where_we_say_it_is_on_the_hand(scene):
    reset(scene.model, scene.data)
    tcp, camera = scene.data.site("tcp"), scene.data.camera("wrist")
    gripper = make_transform(tcp.xmat.reshape(3, 3), tcp.xpos)
    # MuJoCo's cameras have y up and look along -z; ours have y down and look along z
    seen = make_transform(camera.xmat.reshape(3, 3) @ np.diag([1, -1, -1]), camera.xpos)
    np.testing.assert_allclose(invert(gripper) @ seen, GRIPPER_FROM_CAMERA, atol=1e-6)


def test_depth_becomes_points_on_the_can(scene):
    reset(scene.model, scene.data)
    depth = camera_readings(scene.renderer, scene.data)["wrist_depth"] / 1000
    tcp = scene.data.site("tcp")
    camera = make_transform(tcp.xmat.reshape(3, 3), tcp.xpos) @ GRIPPER_FROM_CAMERA
    points = point_cloud(depth, scene.true_mask()) @ camera[:3, :3].T + camera[:3, 3]
    can = scene.data.geom("can_0")
    off = distance_to_surface(points, can.xpos, can.xmat.reshape(3, 3)[:, 2], RADIUS, LENGTH)
    # A real can's lid sits about 5 mm below its rim, so only the side matches a plain cylinder closely
    side = points[:, 2] < 0.09
    assert side.sum() > 200 and np.percentile(np.abs(off[side]), 90) < 0.003
    assert np.abs(off).max() < 0.012
    # Why the middle of the cloud is not the middle of the can
    assert np.linalg.norm(points.mean(axis=0) - can.xpos) > 0.02


def test_distance_to_a_cylinder():
    points = np.array([[0.05, 0, 0], [0, 0, 0.06], [0, 0, 0], [0.03, 0, 0]])
    np.testing.assert_allclose(distance_to_surface(points, np.zeros(3), np.array([0, 0, 1.0]), 0.03, 0.1), [0.02, 0.01, -0.03, 0], atol=1e-12)


@pytest.mark.parametrize(
    "rotation, height", [(np.eye(3), LENGTH / 2), (rot_x(np.pi / 2), RADIUS), (rot_y(np.pi / 2), RADIUS), (rot_x(0.5), 0.15)]
)
def test_finds_the_can_however_it_lies(scene, rotation, height):
    reset(scene.model, scene.data)
    position = np.array([0.52, 0.06, height])
    scene.lay_can(position, rotation)
    centre, axis = CanFinder(scene.model, RADIUS, LENGTH, scene.true_mask, depth_noise=0.01)(scene.data)
    assert np.linalg.norm(centre - position) < 0.008
    assert np.degrees(np.arccos(min(1, abs(axis @ rotation[:, 2])))) < 5


def test_out_of_sight_the_can_stays_put_unless_it_is_held(scene):
    reset(scene.model, scene.data)
    finder = CanFinder(scene.model, RADIUS, LENGTH, scene.true_mask)
    centre, _ = finder(scene.data)
    nothing, far, gripper = np.zeros((HEIGHT, WIDTH), bool), np.ones((HEIGHT, WIDTH)), finder.last_gripper
    finder.find_mask = lambda _image: nothing
    lifted = make_transform(position=(0, 0, 0.1)) @ gripper
    np.testing.assert_allclose(finder.locate(None, far, lifted, holding=False)[0], centre, atol=1e-9)
    assert not finder.saw_it
    higher = make_transform(position=(0, 0, 0.1)) @ lifted
    np.testing.assert_allclose(finder.locate(None, far, higher, holding=True)[0], centre + [0, 0, 0.1], atol=1e-9)


def test_can_must_be_in_view_to_start(scene):
    finder = CanFinder(scene.model, RADIUS, LENGTH, lambda _image: np.zeros((HEIGHT, WIDTH), bool))
    with pytest.raises(ValueError, match="in view"):
        finder(scene.data)


def test_the_tracker_does_not_hoard_pictures(scene):
    pytest.importorskip("transformers")
    from hdr.vision.object_masks import LiveMask

    reset(scene.model, scene.data)
    image = camera_readings(scene.renderer, scene.data)["wrist_image"]
    tracker = LiveMask("a red can" if len(scene.can) == 1 else "a tomato soup can")
    try:
        masks = [tracker(image) for _ in range(20)]
    except OSError:
        pytest.skip("the detector is not downloaded")
    assert not any(picture is not None for picture in tracker.session.processed_frames.values())
    assert len(tracker.session.output_dict_per_obj[0]["non_cond_frame_outputs"]) <= 16
    true = scene.true_mask()
    assert (masks[-1] & true).sum() / (masks[-1] | true).sum() > 0.9
