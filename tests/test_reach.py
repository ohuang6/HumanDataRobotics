import mujoco
import numpy as np
import pytest

from hdr.kinematics.transforms import make_transform
from hdr.motion.reach import CONTROL_PERIOD, MAX_JOINT_SPEED, SPEED, SURFACE_CLEARANCE, command_at, plan_reach, quintic, straight_line
from hdr.sim.scene import HOME_ARM_QPOS, build_model, reset


@pytest.fixture(scope="module")
def model():
    return build_model(items=())


def follow(model, data, path):
    for step in range(round(len(path) * CONTROL_PERIOD / model.opt.timestep)):
        data.ctrl[:7] = command_at(path, step * model.opt.timestep)
        mujoco.mj_step(model, data)


def test_reaches_one_point_after_another(model):
    data = mujoco.MjData(model)
    reset(model, data)
    for x, y in [(0.45, 0.0), (0.55, 0.3), (0.35, -0.35), (0.65, 0.0), (0.0, 0.5), (0.0, -0.5)]:
        path = plan_reach(data.ctrl[:7], (x, y, 0.0))
        assert path is not None, (x, y)
        assert np.abs(np.diff(path, axis=0)).max() <= MAX_JOINT_SPEED * CONTROL_PERIOD + 1e-9
        follow(model, data, path)
        np.testing.assert_allclose(data.site("tcp").xpos, [x, y, SURFACE_CLEARANCE], atol=0.003)
        np.testing.assert_allclose(data.site("tcp").xmat.reshape(3, 3)[:, 2], [0, 0, -1], atol=0.01)
        assert data.ncon == 0, "the gripper should stop just above the table"


def test_out_of_reach_point_is_refused():
    assert plan_reach(HOME_ARM_QPOS, (0.95, 0.5, 0.0)) is None


def test_quintic_starts_and_ends_at_rest():
    s = np.polynomial.Polynomial([0, 0, 0, 10, -15, 6])
    u = np.linspace(0, 1, 11)
    np.testing.assert_allclose(quintic(u), s(u), atol=1e-12)
    for order, ends in [(0, [0, 1]), (1, [0, 0]), (2, [0, 0])]:
        np.testing.assert_allclose([s.deriv(order)(0), s.deriv(order)(1)], ends, atol=1e-12)


def test_straight_line_is_straight_and_keeps_to_the_speed_limit():
    start, end = make_transform(position=(0.3, -0.2, 0.3)), make_transform(position=(0.6, 0.2, 0.3))
    points = np.array([start[:3, 3], *(T[:3, 3] for T in straight_line(start, end))])
    np.testing.assert_allclose(points[-1], end[:3, 3])
    np.testing.assert_allclose(np.cross(points - points[0], end[:3, 3] - points[0]), 0, atol=1e-12)
    speeds = np.linalg.norm(np.diff(points, axis=0), axis=1) / CONTROL_PERIOD
    assert speeds.max() <= SPEED + 1e-9
    assert speeds[0] < 0.01 * SPEED and speeds[-1] < 0.01 * SPEED


def test_no_move_needs_no_commands():
    assert straight_line(np.eye(4), np.eye(4)) == []


def test_command_at_blends_between_planned_poses():
    path = [np.zeros(7), np.ones(7)]
    np.testing.assert_allclose(command_at(path, -1), 0)
    np.testing.assert_allclose(command_at(path, CONTROL_PERIOD / 4), 0.25)
    np.testing.assert_allclose(command_at(path, 99), 1)


def test_motion_is_smooth(model):
    data = mujoco.MjData(model)
    reset(model, data)
    path = plan_reach(data.ctrl[:7], (0.55, 0.3, 0.0))
    velocity, J = [], np.zeros((3, model.nv))
    for step in range(round(len(path) * CONTROL_PERIOD / model.opt.timestep)):
        data.ctrl[:7] = command_at(path, step * model.opt.timestep)
        mujoco.mj_step(model, data)
        mujoco.mj_jacSite(model, data, J, None, model.site("tcp").id)
        velocity.append(J @ data.qvel)
    acceleration = np.linalg.norm(np.diff(velocity, axis=0), axis=1) / model.opt.timestep
    assert acceleration.max() < 3.0  # m/s^2
