import mujoco
import numpy as np
import pytest

from hdr.kinematics.inverse import closest_ik, solve_ik
from hdr.kinematics.panda import FRAMES, JOINT_HIGH, JOINT_LOW, all_frames, forward_kinematics, jacobian
from hdr.kinematics.transforms import (
    invert,
    make_transform,
    rot_x,
    rot_y,
    rot_z,
    rotation_to_vector,
    transform_point,
    vector_to_rotation,
)
from hdr.sim.scene import HOME_ARM_QPOS, build_model


def test_rotations_turn_the_right_way():
    # Right-hand rule: a quarter turn about z takes x to y, about x takes y to z, about y takes z to x
    x, y, z = np.eye(3)
    np.testing.assert_allclose(rot_z(np.pi / 2) @ x, y, atol=1e-12)
    np.testing.assert_allclose(rot_x(np.pi / 2) @ y, z, atol=1e-12)
    np.testing.assert_allclose(rot_y(np.pi / 2) @ z, x, atol=1e-12)


def test_invert_and_transform_point():
    T = make_transform(rot_z(0.3) @ rot_x(-1.1), (0.4, -0.2, 0.7))
    np.testing.assert_allclose(T @ invert(T), np.eye(4), atol=1e-12)
    point = np.array([0.1, 0.2, 0.3])
    np.testing.assert_allclose(transform_point(invert(T), transform_point(T, point)), point, atol=1e-12)


def test_every_frame_matches_mujoco():
    model = build_model()
    data = mujoco.MjData(model)
    rng = np.random.default_rng(0)
    low, high = model.jnt_range[:7].T
    for _ in range(200):
        q = rng.uniform(low, high)
        data.qpos[:7] = q
        mujoco.mj_kinematics(model, data)
        ours = all_frames(q)
        for name in FRAMES:
            if name == "tcp":
                R, p = data.site(name).xmat, data.site(name).xpos
            else:
                R, p = data.body(name).xmat, data.body(name).xpos
            np.testing.assert_allclose(ours[name], make_transform(R.reshape(3, 3), p), atol=1e-6, err_msg=name)


def test_wrong_number_of_joints_is_rejected():
    with pytest.raises(ValueError):
        forward_kinematics([0, 0, 0])


def test_joint_limits_match_the_model():
    low, high = build_model().jnt_range[:7].T
    np.testing.assert_allclose(JOINT_LOW, low)
    np.testing.assert_allclose(JOINT_HIGH, high)


def test_jacobian_matches_mujoco():
    model = build_model()
    data = mujoco.MjData(model)
    rng = np.random.default_rng(1)
    for _ in range(100):
        q = rng.uniform(JOINT_LOW, JOINT_HIGH)
        data.qpos[:7] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        J = np.zeros((6, model.nv))
        mujoco.mj_jacSite(model, data, J[:3], J[3:], model.site("tcp").id)
        np.testing.assert_allclose(jacobian(q), J[:, :7], atol=1e-6)


@pytest.mark.parametrize("vector", [(0, 0, 0), (1e-9, 0, 0), (0.3, -1.2, 0.5), (0, np.pi, 0), (1.8, 0, 2.5)])
def test_rotation_vector_round_trip(vector):
    R = vector_to_rotation(vector)
    np.testing.assert_allclose(vector_to_rotation(rotation_to_vector(R)), R, atol=1e-6)


def test_ik_reaches_poses_and_respects_limits():
    # Targets come from real joint angles, so they are known to be reachable
    rng = np.random.default_rng(2)
    for _ in range(50):
        T = forward_kinematics(HOME_ARM_QPOS + rng.uniform(-0.6, 0.6, 7))
        q = solve_ik(T, HOME_ARM_QPOS)
        assert q is not None
        np.testing.assert_allclose(forward_kinematics(q), T, atol=1.1e-3)
        assert (q >= JOINT_LOW).all() and (q <= JOINT_HIGH).all()


def test_ik_reports_unreachable():
    assert solve_ik(make_transform(rot_x(np.pi), (1.5, 0, 0.2)), HOME_ARM_QPOS) is None


def test_closest_ik_goes_as_far_as_it_can():
    far = make_transform(rot_x(np.pi), (1.5, 0, 0.3))  # beyond the arm's reach
    q = HOME_ARM_QPOS
    for _ in range(20):
        after = closest_ik(far, q, max_change=0.3)
        assert np.abs(after - q).max() <= 0.3 + 1e-9
        q = after
    assert np.linalg.norm(forward_kinematics(q)[:3, 3] - far[:3, 3]) < 0.85  # home is 0.97 m away
    near = forward_kinematics(HOME_ARM_QPOS + 0.1)
    np.testing.assert_allclose(forward_kinematics(closest_ik(near, HOME_ARM_QPOS, 1.0)), near, atol=1e-3)
