import mujoco
import numpy as np
import pytest

from hdr.kinematics.panda import forward_kinematics
from hdr.kinematics.transforms import invert, make_transform, rot_x, rot_y, rot_z
from hdr.learn.can import CanHeld
from hdr.learn.get_ready import CLEARANCE, plan_to_start, ready_poses
from hdr.sim.scene import ALL_ITEMS, HOME_ARM_QPOS, build_model, reset

STANDING = make_transform(position=(0.5, 0.0, 0.05))
LYING = make_transform(rot_y(np.pi / 2), (0.5, 0.0, 0.034))  # pointing along x
FROM_THE_SIDE = make_transform(rot_z(0.4) @ rot_y(np.radians(110)), (0.38, 0.0, 0.18))
FROM_ABOVE = make_transform(rot_x(np.pi), (0.45, 0.0, 0.25))
STARTS = np.array([(FROM_THE_SIDE, STANDING), (FROM_ABOVE, LYING)])


def test_the_same_can_gives_the_clips_own_start():
    np.testing.assert_allclose(ready_poses(STARTS, STANDING[:3, 3], STANDING[:3, 2])[0], FROM_THE_SIDE, atol=1e-12)
    np.testing.assert_allclose(ready_poses(STARTS, LYING[:3, 3], LYING[:3, 2])[0], FROM_ABOVE, atol=1e-12)


@pytest.mark.parametrize("sign", [1, -1])  # a can has no front or back
def test_the_gripper_starts_at_the_same_place_seen_from_a_turned_can(sign):
    can = make_transform(rot_z(0.6), (0.1, 0.2, 0)) @ LYING
    pose = ready_poses(STARTS, can[:3, 3], sign * can[:3, 2])[0]
    np.testing.assert_allclose(invert(can) @ pose, invert(LYING) @ FROM_ABOVE, atol=1e-9)


def test_the_clip_with_the_most_similar_can_comes_first():
    turned = make_transform(position=(0.5, 0, 0)) @ make_transform(rot_z(1.2)) @ make_transform(position=(-0.5, 0, 0))
    starts = np.array([(FROM_ABOVE, LYING), (turned @ FROM_ABOVE, turned @ LYING)])
    np.testing.assert_allclose(ready_poses(starts, LYING[:3, 3], (turned @ LYING)[:3, 2])[0], turned @ FROM_ABOVE, atol=1e-9)


def test_the_path_ends_at_the_start_and_stays_clear_of_the_can():
    path = plan_to_start(HOME_ARM_QPOS, STARTS, STANDING[:3, 3], STANDING[:3, 2])
    np.testing.assert_allclose(forward_kinematics(path[-1]), FROM_THE_SIDE, atol=2e-3)
    assert min(np.linalg.norm(forward_kinematics(q)[:3, 3] - STANDING[:3, 3]) for q in path) > CLEARANCE


def test_no_plan_without_a_usable_clip():
    assert plan_to_start(HOME_ARM_QPOS, STARTS[:0], STANDING[:3, 3], STANDING[:3, 2]) is None
    inside_the_can = np.array([(STANDING @ make_transform(rot_x(np.pi)), STANDING)])
    assert plan_to_start(HOME_ARM_QPOS, inside_the_can, STANDING[:3, 3], STANDING[:3, 2]) is None


@pytest.mark.parametrize(("degrees", "knocked"), [(5, False), (40, True)])
def test_tipping_the_can_before_a_grip_counts_as_knocking_it(degrees, knocked):
    model = build_model(tuple(item for item in ALL_ITEMS if item.name == "can"))
    data = mujoco.MjData(model)
    reset(model, data)
    mujoco.mj_forward(model, data)
    held = CanHeld(model, data)
    half = np.radians(degrees) / 2
    data.joint("can_free").qpos[3:] = [np.cos(half), np.sin(half), 0, 0]
    mujoco.mj_forward(model, data)
    assert not held.update(data)
    assert held.knocked is knocked
