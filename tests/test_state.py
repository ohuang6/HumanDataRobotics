from dataclasses import replace

import numpy as np
import pytest
import torch

from hdr.kinematics.transforms import make_transform, rot_x, rot_z, vector_to_rotation
from hdr.learn.controller import _near
from hdr.learn.state import SQUEEZE, Motion, StatePolicy, apply_action, make_actions, make_states, nudged


@pytest.fixture
def motion():
    """A curving, turning path past a leaning can."""
    t = np.linspace(0, 1, 40)
    grippers = np.array(
        [make_transform(rot_x(np.pi) @ vector_to_rotation([0.2 * s, 0.3 * s, s]), (0.4 + 0.1 * s, 0.2 * s**2, 0.4 - 0.3 * s)) for s in t]
    )
    axis = np.array([0.6, 0.0, 0.8])
    return Motion(grippers, 0.08 - 0.03 * t, np.tile([0.5, 0.2, 0.05], (40, 1)), np.tile(axis, (40, 1)))


def test_state_of_a_gripper_above_an_object():
    gripper = make_transform(rot_x(np.pi), (0.5, 0.1, 0.30))  # pointing straight down
    state = make_states(Motion(gripper[None], np.array([0.08]), np.array([[0.5, 0.1, 0.05]])))[0]
    np.testing.assert_allclose(state, [0, 0, 0.25, 0, 0, 0, 0, 0, -1, 0.30, 0.08, 0], atol=1e-12)


def test_state_is_the_same_wherever_the_pickup_happens(motion):
    elsewhere = make_transform(rot_z(0.7), (0.1, -0.3, 0))
    moved = Motion(
        elsewhere @ motion.grippers,
        motion.openings,
        motion.object_positions @ elsewhere[:3, :3].T + elsewhere[:3, 3],
        motion.object_axes @ elsewhere[:3, :3].T,
    )
    np.testing.assert_allclose(make_states(moved), make_states(motion), atol=1e-12)
    np.testing.assert_allclose(make_actions(moved, 5), make_actions(motion, 5), atol=1e-9)


def test_upside_down_can_gives_the_same_state(motion):
    np.testing.assert_allclose(make_states(replace(motion, object_axes=-motion.object_axes)), make_states(motion))


def test_actions_lead_to_the_demos_next_pose(motion):
    actions = make_actions(motion, 5)
    for i in (0, 10, 34):
        target, finger = apply_action(motion.grippers[i], actions[i])
        np.testing.assert_allclose(target, motion.grippers[i + 5], atol=1e-9)
        assert finger == pytest.approx(motion.openings[i + 5] / 2)
    np.testing.assert_allclose(actions[-1, :6], 0, atol=1e-9)


def test_nudged_copies_still_aim_for_the_same_place(motion):
    # Rebuild where the nudged gripper was from its state, then apply its action
    motion = replace(motion, object_axes=None)
    states, actions = nudged(motion, 5, np.random.default_rng(0))
    clean = make_states(motion)
    assert 0.003 < np.abs(states[:, 9] - clean[:, 9]).mean() < 0.05  # it really was moved
    up_now, height = states[:, 6:9], states[:, 9]
    climbs = np.einsum("ni,ni->n", up_now, actions[:, :3])
    np.testing.assert_allclose(height + climbs, motion.grippers[np.minimum(np.arange(40) + 5, 39), 2, 3], atol=1e-9)


def test_tiny_wobbles_do_not_cause_wild_actions(motion):
    level = replace(motion, grippers=motion.grippers.copy())
    level.grippers[:, :3, :3] = rot_x(np.pi)
    states, actions = (torch.as_tensor(x, dtype=torch.float32) for x in (make_states(level), make_actions(level, 5)))
    policy = StatePolicy(states, actions)
    assert policy.state_std[6:9].min() >= 0.1 - 1e-6


def test_grasp_is_finished_before_lifting_and_pressed_while_held(motion):
    held = np.arange(40) >= 20
    motion = replace(motion, held=held)
    actions = make_actions(motion, 5)
    # Row 18 aims for the grasp at row 20, not row 23. Row 25 aims for row 30 as usual
    for row, goal in ((18, 20), (10, 15), (25, 30)):
        np.testing.assert_allclose(apply_action(motion.grippers[row], actions[row])[0], motion.grippers[goal], atol=1e-9)
    assert actions[10, 6] == pytest.approx(motion.openings[15])
    assert actions[25, 6] == pytest.approx(motion.openings[30] - SQUEEZE)
    np.testing.assert_array_equal(make_states(motion)[:, 11], held)


def test_a_held_object_moves_with_the_nudged_gripper(motion):
    motion = replace(motion, held=np.arange(40) >= 20, object_axes=None)
    states, clean = nudged(motion, 5, np.random.default_rng(0))[0], make_states(motion)
    distance = np.linalg.norm(states[:, :3], axis=1) - np.linalg.norm(clean[:, :3], axis=1)
    assert np.abs(distance[20:]).max() < 1e-9 < np.abs(distance[:20]).mean()


def test_commands_do_not_run_away_from_a_stuck_gripper():
    stuck = make_transform(rot_x(np.pi), (0.5, 0, 0.05))
    pulled = _near(stuck, make_transform(rot_x(np.pi), (0.5, 0, -0.10)))
    np.testing.assert_allclose(pulled[:3, 3], [0.5, 0, 0.03], atol=1e-9)
    close = make_transform(rot_x(np.pi), (0.51, 0, 0.05))
    np.testing.assert_allclose(_near(stuck, close), close, atol=1e-9)
