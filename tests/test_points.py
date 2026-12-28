from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hdr.kinematics.transforms import invert, make_transform, rot_x, rot_z
from hdr.learn.controller import PointController
from hdr.learn.points import GRIPPER, SHOWN, PointPolicy, seen_from_gripper, train_on_points
from hdr.learn.state import Motion, make_states, nudge
from hdr.sim.scene import FINGER_CLOSED, FINGER_OPEN

CLOUD = np.random.default_rng(0).uniform(-0.03, 0.03, (SHOWN, 3))


@pytest.fixture
def motion():
    """Straight down onto a turned object, which is held for the last ten rows."""
    rows = 40
    grippers = np.array([make_transform(rot_x(np.pi) @ rot_z(0.3), (0.5, 0.1, z)) for z in np.linspace(0.3, 0.05, rows)])
    objects = np.tile(make_transform(rot_z(0.8), (0.52, 0.1, 0.03)), (rows, 1, 1))
    held = np.arange(rows) >= rows - 10
    return Motion(grippers, 0.08 - 0.04 * held, objects[:, :3, 3], objects[:, :3, 0], held, objects[:, :3, 2], np.full(3, 0.06), held)


def test_the_robot_and_the_videos_show_the_policy_the_same(motion):
    in_robot_frame = CLOUD @ rot_z(0.8).T + [0.52, 0.1, 0.03]
    finder = SimpleNamespace(cloud=lambda data: in_robot_frame)
    points, gripper = PointController.look(SimpleNamespace(find_object=finder), None, motion.grippers[5], 0.08, False)
    turn, move = seen_from_gripper(motion)
    np.testing.assert_allclose(points, CLOUD @ turn[5].T + move[5], atol=1e-9)
    np.testing.assert_allclose(points, (in_robot_frame - motion.grippers[5, :3, 3]) @ motion.grippers[5, :3, :3], atol=1e-9)
    np.testing.assert_allclose(gripper, make_states(motion)[5, GRIPPER], atol=1e-9)


def test_a_held_object_moves_along_with_a_nudged_gripper(motion):
    moved = nudge(motion, np.random.default_rng(0))
    offset = moved.grippers[:, :3, 3] - motion.grippers[:, :3, 3]
    np.testing.assert_allclose(moved.object_positions - motion.object_positions, offset * motion.held[:, None], atol=1e-12)


def test_the_order_of_the_points_does_not_matter():
    policy, points, gripper = PointPolicy(), torch.rand(1, 50, 3), torch.rand(1, len(GRIPPER))
    np.testing.assert_allclose(policy(points, gripper).detach(), policy(points[:, torch.randperm(50)], gripper).detach(), atol=1e-6)


def test_it_learns_the_way_to_the_object(motion):
    policy = train_on_points([motion], [CLOUD], ahead=5, nudges=2, steps=300)
    to_gripper = invert(motion.grippers[10])
    points = (CLOUD @ rot_z(0.8).T + [0.52, 0.1, 0.03]) @ to_gripper[:3, :3].T + to_gripper[:3, 3]
    inputs = (torch.as_tensor(x, dtype=torch.float32)[None] for x in (points, make_states(motion)[10, GRIPPER]))
    down = 5 * (0.3 - 0.05) / 39
    action = policy.act(*inputs)[0].detach()
    np.testing.assert_allclose(action[:3], [0, 0, down], atol=0.01)
    assert action[6] < 0.3  # too far away to grip


@pytest.mark.parametrize("sure, finger", [(0.2, FINGER_OPEN), (0.8, FINGER_CLOSED)])
def test_the_jaws_are_either_open_or_closing(sure, finger):
    assert PointController.finger(None, sure) == finger
