import mujoco
import numpy as np
import pytest

from hdr.data.demos import record_demo
from hdr.sim.scene import FINGER_CLOSED, HOME_ARM_QPOS, build_model, reset
from hdr.sim.sensors import IMAGE_HEIGHT, IMAGE_WIDTH, body_readings, camera_readings


@pytest.fixture(scope="module")
def model():
    return build_model()


@pytest.fixture(scope="module")
def renderer(model):
    with mujoco.Renderer(model, height=IMAGE_HEIGHT, width=IMAGE_WIDTH) as renderer:
        yield renderer


@pytest.fixture(scope="module")
def demo(model, renderer):
    return record_demo(model, renderer, seed=1)


@pytest.fixture
def data(model):
    data = mujoco.MjData(model)
    reset(model, data)
    return data


def run(model, data, seconds):
    for _ in range(round(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)


def test_at_rest_the_arm_feels_nothing(model, data):
    run(model, data, 1.0)
    sensed = body_readings(model, data)
    np.testing.assert_allclose(sensed["joint_angles"], HOME_ARM_QPOS, atol=0.01)
    np.testing.assert_allclose(sensed["joint_torques"], 0, atol=0.1)
    assert sensed["grip_force"] == 0


def test_joint_torques_feel_a_push_on_the_gripper(model, data):
    push = np.array([0, 0, -10.0])
    data.xfrc_applied[model.body("hand").id, :3] = push
    run(model, data, 3.0)
    # At rest the motors must cancel the push: torque = -(Jacobian transposed) x force
    J = np.zeros((3, model.nv))
    mujoco.mj_jacBodyCom(model, data, J, None, model.body("hand").id)
    np.testing.assert_allclose(body_readings(model, data)["joint_torques"], -(J.T @ push)[:7], atol=0.1)


def test_closing_empty_jaws_is_not_a_grip(model, data):
    data.ctrl[7] = FINGER_CLOSED
    run(model, data, 1.0)
    sensed = body_readings(model, data)
    assert sensed["finger_positions"].sum() < 0.002
    assert sensed["grip_force"] == 0


def test_grip_force_shows_when_the_ball_is_held(demo):
    assert demo["grip_force"][demo["phase"] == "move"].max() == 0
    holding = demo["grip_force"][demo["phase"] == "hold"]
    np.testing.assert_allclose(holding, 35, atol=3)  # the motor's 70 N, shared by two fingers


def test_depth_is_the_distance_to_the_table(model, data, renderer):
    data.joint("ball_free").qpos[:3] = [0.9, 0.5, 0]  # out of the way
    mujoco.mj_forward(model, data)
    depth = camera_readings(renderer, data)["wrist_depth"]
    camera = data.camera("wrist")
    forward = -camera.xmat.reshape(3, 3)[:, 2]
    to_table = camera.xpos[2] / -forward[2]  # along the middle of the view
    assert depth[IMAGE_HEIGHT // 2, IMAGE_WIDTH // 2] == pytest.approx(to_table * 1000, abs=5)


def test_fixed_camera_is_optional(model, data, renderer):
    assert set(camera_readings(renderer, data)) == {"wrist_image", "wrist_depth"}
    assert "third_person_image" in camera_readings(renderer, data, fixed_camera=True)


def test_sensors_are_recorded(demo):
    rows = len(demo["time"])
    assert demo["joint_torques"].shape == (rows, 7)
    assert demo["grip_force"].shape == (rows,)
    assert demo["wrist_depth"].shape == (rows, IMAGE_HEIGHT, IMAGE_WIDTH) and demo["wrist_depth"].dtype == np.uint16
    assert "third_person_image" not in demo
