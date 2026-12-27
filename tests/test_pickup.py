import itertools

import mujoco
import numpy as np
import pytest

from hdr.data.demos import LOG_PERIOD, record_demo
from hdr.motion.pickup import BALL_AREA, PickupExpert, ball_is_lifted, place_ball, random_ball_xy
from hdr.sim.scene import FINGER_CLOSED, FINGER_OPEN, build_model, reset
from hdr.sim.sensors import IMAGE_HEIGHT, IMAGE_WIDTH


@pytest.fixture(scope="module")
def model():
    return build_model()


@pytest.fixture(scope="module")
def demo(model):
    with mujoco.Renderer(model, height=IMAGE_HEIGHT, width=IMAGE_WIDTH) as renderer:
        return record_demo(model, renderer, seed=1)


def run_pickup(model, xy, sabotage=None):
    data = mujoco.MjData(model)
    reset(model, data)
    place_ball(model, data, xy)
    expert = PickupExpert(data)
    if sabotage:
        sabotage(data)
    while expert.phase != "done":
        expert.update(data)
        mujoco.mj_step(model, data)
        assert data.time < 15
    return data


@pytest.mark.parametrize("xy", [*itertools.product(*BALL_AREA), (0.5, 0.0)])
def test_picks_up_the_ball_at_the_corners_and_centre_of_the_area(model, xy):
    assert ball_is_lifted(run_pickup(model, xy))


def test_a_missed_ball_does_not_count_as_a_success(model):
    # Move the ball away after the expert has planned
    data = run_pickup(model, (0.5, 0.0), lambda data: place_ball(model, data, (0.4, 0.15)))
    assert not ball_is_lifted(data)


def test_ball_positions_are_random_repeatable_and_inside_the_area():
    points = np.array([random_ball_xy(np.random.default_rng([0, i])) for i in range(500)])
    low, high = np.array(BALL_AREA).T
    assert (points >= low).all() and (points <= high).all()
    assert (np.ptp(points, axis=0) > 0.95 * (high - low)).all()
    np.testing.assert_array_equal(points[7], random_ball_xy(np.random.default_rng([0, 7])))


def test_demo_is_complete(model, demo):
    rows = len(demo["time"])
    assert demo["success"]
    assert all(len(values) == rows for name, values in demo.items() if name != "success")
    np.testing.assert_allclose(np.diff(demo["time"]), LOG_PERIOD, atol=1e-9)
    assert list(dict.fromkeys(demo["phase"])) == ["move", "clamp", "lift", "hold"]
    assert demo["wrist_image"].shape == (rows, IMAGE_HEIGHT, IMAGE_WIDTH, 3)
    assert demo["finger_target"][0] == FINGER_OPEN and demo["finger_target"][-1] == FINGER_CLOSED
    assert demo["ball_position"][-1, 2] - demo["ball_position"][0, 2] > 0.2


def test_every_row_describes_a_single_moment(model, demo):
    # Rebuilding the scene from the saved simulator state must give the same gripper and ball
    data = mujoco.MjData(model)
    for i in range(0, len(demo["time"]), 25):
        data.qpos[:], data.qvel[:] = demo["sim_qpos"][i], demo["sim_qvel"][i]
        mujoco.mj_forward(model, data)
        np.testing.assert_allclose(data.site("tcp").xpos, demo["gripper_position"][i], atol=1e-9)
        np.testing.assert_allclose(data.geom("ball_0").xpos, demo["ball_position"][i], atol=1e-9)


def test_wrist_camera_sees_the_ball_until_it_is_lifted(demo):
    red, _, blue = np.moveaxis(demo["wrist_image"].astype(int), -1, 0)
    blue_pixels = (blue > red + 40).sum(axis=(1, 2))
    assert blue_pixels.min() > 30
