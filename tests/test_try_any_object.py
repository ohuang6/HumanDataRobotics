import sys
from collections import deque
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

from hdr.sim.scans import load_scan
from hdr.sim.scene import HOME_ARM_QPOS, REPO_ROOT, scan_item

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from try_any_object import NEXT, TryObject, make_scene, policy_starter  # noqa: E402
from try_can import DOWN, LEFT  # noqa: E402

if not scan_item("foam brick").scan.exists():
    pytest.skip("needs the 3D scans, see scripts/prepare_scans.py", allow_module_level=True)
KINDS = [(kind, load_scan(scan_item(kind).scan)[2], 2) for kind in ("foam brick", "marker")]


class Push:
    """Stands in for the policy: swings the arm away."""

    def update(self, data):
        data.ctrl[0] = 0.5


@pytest.fixture
def game():
    model, data = make_scene(KINDS)
    mouse = SimpleNamespace(select=0, localpos=np.zeros(3), active=0, refpos=np.zeros(3), refquat=np.array([1.0, 0, 0, 0]))
    viewer = SimpleNamespace(perturb=mouse, cam=SimpleNamespace(azimuth=90.0))
    return TryObject(model, data, viewer, deque(), lambda data: Push(), KINDS)


def play(game, seconds):
    for _ in range(round(seconds / game.model.opt.timestep)):
        game.update()
        mujoco.mj_step(game.model, game.data)


def test_switching_objects_and_sides(game):
    game.keys.append(NEXT)
    play(game, 0.5)
    assert game.name == "marker"
    assert game.data.body("marker").xpos[2] == pytest.approx(KINDS[1][1][2] / 2, abs=2e-3)
    assert game.data.body("foam_brick").xpos[2] < -1  # put away
    game.keys.extend([NEXT, DOWN, LEFT])  # back to the brick, on another side, turned a little
    play(game, 0.5)
    brick = game.data.body("foam_brick")
    assert game.name == "foam brick" and brick.xpos[2] == pytest.approx(KINDS[0][1][0] / 2, abs=2e-3)
    assert abs(brick.xmat.reshape(3, 3)[2, 0]) == pytest.approx(1, abs=1e-3)


@pytest.mark.parametrize("exact", [True, False])
def test_the_robot_is_told_or_finds_the_object_on_the_table(game, exact):
    from hdr.learn.state import BOX_STATE_SIZE, StatePolicy

    nothing = torch.zeros(0, 2, 4, 4), torch.zeros(0, 3)
    saved = {"weights": StatePolicy(size=BOX_STATE_SIZE).state_dict(), "starts": nothing[0], "sizes": nothing[1], "horizon": 0.4}
    game.keys.append(NEXT)
    play(game, 0.5)
    position, long_side, _, sizes = policy_starter(game.model, saved, KINDS, exact)(game.data).find_object(game.data)
    marker = game.data.body("marker")
    np.testing.assert_allclose(position, marker.xpos, atol=0.005)
    assert abs(long_side @ marker.xmat.reshape(3, 3)[:, 0]) > np.cos(np.radians(12))
    np.testing.assert_allclose(sizes, KINDS[1][1], atol=0.015)


def test_cancelling_brings_everything_back(game):
    game.keys.append(257)
    play(game, 1.0)
    assert game.status == "Running" and game.data.qpos[0] > 0.2
    game.keys.append(256)
    play(game, 0.3)
    assert game.status == "Cancelled" and game.tries == 0
    np.testing.assert_allclose([game.data.joint(f"joint{i}").qpos[0] for i in range(1, 8)], HOME_ARM_QPOS, atol=0.02)


def test_the_policy_that_sees_points_gets_the_ones_on_the_object(game):
    from hdr.learn.points import SHOWN, PointPolicy

    nothing = torch.zeros(0, 2, 4, 4), torch.zeros(0, 3)
    saved = {"weights": PointPolicy().state_dict(), "starts": nothing[0], "sizes": nothing[1], "horizon": 0.4}
    game.keys.append(NEXT)
    play(game, 0.5)
    ready = policy_starter(game.model, saved, KINDS)(game.data)
    ready.update(game.data)
    points, _ = ready.driver.look(game.data, np.eye(4), 0.08, False)
    marker = game.data.body("marker")
    assert len(points) == SHOWN
    outside = np.abs((points - marker.xpos) @ marker.xmat.reshape(3, 3)) - KINDS[1][1] / 2
    assert np.quantile(outside.max(axis=1), 0.95) < 0.01
