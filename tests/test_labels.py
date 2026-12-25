import mujoco
import numpy as np
import pytest

from hdr.data.demos import LOG_PERIOD, record_demo
from hdr.data.labels import apply_action, label_demo
from hdr.kinematics.inverse import solve_ik
from hdr.kinematics.panda import forward_kinematics
from hdr.kinematics.transforms import rot_x
from hdr.motion.pickup import ball_is_lifted, place_ball
from hdr.sim.scene import HOME_ARM_QPOS, build_model, reset


def small_demo(rotation):
    """The gripper moves 1 cm per row along the base's y axis while the jaws close."""
    rows = 6
    return {
        "gripper_position": np.outer(np.arange(rows), [0, 0.01, 0]),
        "gripper_rotation": np.tile(rotation, (rows, 1, 1)),
        "finger_positions": np.repeat(np.linspace(0.04, 0.03, rows)[:, None], 2, axis=1),
    }


def test_labels_look_ahead_and_stop_at_the_last_row():
    action = label_demo(small_demo(np.eye(3)), horizon=2 * LOG_PERIOD)
    np.testing.assert_allclose(action[:, 1], [0.02, 0.02, 0.02, 0.02, 0.01, 0], atol=1e-12)
    np.testing.assert_allclose(action[0], [0, 0.02, 0, 2 * 0.036], atol=1e-12)
    np.testing.assert_allclose(action[-1], [0, 0, 0, 0.06], atol=1e-12)


def test_moves_are_along_the_grippers_own_axes():
    # Pointing down, the gripper's y axis is the opposite of the base's
    action = label_demo(small_demo(rot_x(np.pi)), horizon=LOG_PERIOD)
    np.testing.assert_allclose(action[0, :3], [0, -0.01, 0], atol=1e-12)


def test_applying_an_action_undoes_the_labelling():
    start = np.eye(4)
    start[:3, :3], start[:3, 3] = rot_x(np.pi), (0.5, 0.1, 0.3)
    target, finger = apply_action(start, np.array([0.01, 0.02, 0.03, 0.06]))
    np.testing.assert_allclose(target[:3, 3], [0.51, 0.08, 0.27])
    np.testing.assert_allclose(target[:3, :3], start[:3, :3])
    assert finger == pytest.approx(0.03)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_replaying_the_labels_picks_up_the_ball(seed):
    model = build_model()
    with mujoco.Renderer(model, height=12, width=16) as renderer:
        demo = record_demo(model, renderer, seed)
    actions, ahead = label_demo(demo), 10

    data = mujoco.MjData(model)
    reset(model, data)
    place_ball(model, data, demo["ball_position"][0, :2])
    target, q = forward_kinematics(HOME_ARM_QPOS), HOME_ARM_QPOS
    for action in actions[::ahead]:
        target, finger = apply_action(target, action)
        q = solve_ik(target, q)
        start, end = data.ctrl.copy(), np.append(q, finger)
        steps = round(ahead * LOG_PERIOD / model.opt.timestep)
        for step in range(1, steps + 1):
            data.ctrl[:] = start + step / steps * (end - start)
            mujoco.mj_step(model, data)
    for _ in range(100):  # let the arm catch up with its last command
        mujoco.mj_step(model, data)
    assert ball_is_lifted(data)
