import sys
from collections import deque
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from hdr.learn.can import TIME_LIMIT
from hdr.sim.scene import HOME_ARM_QPOS, REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from try_can import DOWN, LEFT, TryCan, make_scene  # noqa: E402

ENTER = 257


class Push:
    """Stands in for the policy: swings the arm away."""

    def update(self, data):
        data.ctrl[0] = 0.5


@pytest.fixture
def game():
    model, data = make_scene()
    mouse = SimpleNamespace(select=0, localpos=np.zeros(3), active=0, refpos=np.zeros(3), refquat=np.array([1.0, 0, 0, 0]))
    viewer = SimpleNamespace(perturb=mouse, cam=SimpleNamespace(azimuth=90.0))
    return TryCan(model, data, viewer, deque(), lambda data: Push())


def play(game, seconds):
    for _ in range(round(seconds / game.model.opt.timestep)):
        game.update()
        mujoco.mj_step(game.model, game.data)


def can(game):
    return game.data.geom("can_0").xpos.copy(), game.data.geom("can_0").xmat.reshape(3, 3)[:, 2].copy()


def test_double_click_puts_the_can_there(game):
    game.viewer.perturb.localpos = np.array([0.6, -0.2, 0.0])
    play(game, 0.3)
    np.testing.assert_allclose(can(game)[0], [0.6, -0.2, 0.0508], atol=2e-3)


def test_dragging_slides_the_can_along_the_table(game):
    mouse = game.viewer.perturb
    mouse.select, mouse.localpos = game.can_id, np.array([0, 0, 0.05])
    mouse.active, mouse.refpos = 1, np.array([0.5, 0, 0.05])
    play(game, 0.05)
    mouse.refpos = np.array([0.6, 0, 0.15])  # 10 cm to the side, and 10 cm up the screen
    play(game, 0.05)
    mouse.active = 0
    play(game, 0.3)
    np.testing.assert_allclose(can(game)[0], [0.6, 0.1, 0.0508], atol=2e-3)  # the camera looks along +y


def test_arrow_keys_lay_and_turn_the_can(game):
    game.keys.extend([DOWN] + [LEFT] * 6)
    play(game, 0.3)
    centre, axis = can(game)
    assert centre[2] == pytest.approx(0.0336, abs=2e-3)
    assert abs(axis[1]) == pytest.approx(1, abs=1e-2)


def test_enter_sends_the_robot_home_and_the_can_back(game):
    game.keys.append(ENTER)
    play(game, 1.0)
    assert game.status == "Running" and game.data.qpos[0] > 0.2
    game.data.joint("can_free").qpos[:2] = [0.7, 0.3]  # knocked away
    game.keys.append(ENTER)
    game.update()
    np.testing.assert_allclose([game.data.joint(f"joint{i}").qpos[0] for i in range(1, 8)], HOME_ARM_QPOS, atol=0.02)
    np.testing.assert_allclose(can(game)[0][:2], [0.5, 0.0], atol=1e-3)
    assert game.tries == 0


def test_a_miss_is_counted_after_the_time_limit(game):
    game.keys.append(ENTER)
    play(game, TIME_LIMIT + 0.2)
    assert (game.wins, game.tries, game.status) == (0, 1, "Missed.")


@pytest.mark.parametrize("key", [256, 259])
def test_cancelling_resets_everything_without_counting(game, key):
    game.viewer.perturb.localpos = np.array([0.6, -0.2, 0.0])
    game.update()
    game.keys.append(ENTER)
    play(game, 1.0)
    game.data.joint("can_free").qpos[:2] = [0.7, 0.3]  # knocked away
    game.keys.append(key)
    play(game, 0.5)
    assert game.status == "Cancelled" and game.driver is None and game.tries == 0
    np.testing.assert_allclose([game.data.joint(f"joint{i}").qpos[0] for i in range(1, 8)], HOME_ARM_QPOS, atol=0.02)
    np.testing.assert_allclose(can(game)[0], [0.6, -0.2, 0.0508], atol=2e-3)
    game.keys.append(ENTER)
    game.update()
    assert game.status == "Running"  # and it can start again
