import mujoco
import numpy as np
import pytest

from hdr.motion.reach import plan_reach
from hdr.sim.force_graph import ForceGraph
from hdr.sim.forces import NetForce, outside_force
from hdr.sim.scene import ALL_ITEMS, build_model, reset


@pytest.fixture
def scene():
    model = build_model(ALL_ITEMS)
    data = mujoco.MjData(model)
    reset(model, data)
    return model, data


def run(model, data, seconds):
    for _ in range(round(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)


def test_table_holds_up_an_items_weight(scene):
    model, data = scene
    run(model, data, 1.0)
    np.testing.assert_allclose(outside_force(model, data, ("can",)), [0, 0, 0.35 * 9.81], atol=0.05)


def test_gripper_feels_nothing_in_free_space_and_an_upward_push_from_the_table(scene):
    model, data = scene
    run(model, data, 0.5)
    np.testing.assert_allclose(outside_force(model, data), 0, atol=1e-9)

    # Aim 2 cm below the table top, on an empty spot, so the fingers press down
    data.ctrl[:7] = plan_reach(data.ctrl[:7], (0.45, -0.1, -0.02))[-1]
    run(model, data, 3.0)
    push = outside_force(model, data)
    assert push[2] > 5 and push[2] > 3 * np.abs(push[:2]).max()


def test_mouse_drag_counts_as_an_outside_force(scene):
    model, data = scene
    data.xfrc_applied[model.body("hand").id, :3] = [0, 7, 0]
    np.testing.assert_allclose(outside_force(model, data), [0, 7, 0])


def test_net_force_on_a_falling_item_is_its_weight(scene):
    model, data = scene
    data.joint("cube_free").qpos[2] = 1.0
    net_force = NetForce(model, data, "cube")
    run(model, data, 0.1)
    net_force.update()  # skip the start, where the one-step lag shows
    run(model, data, 0.1)
    np.testing.assert_allclose(net_force.update(), [0, 0, -0.10 * 9.81], atol=1e-3)


def test_graph_keeps_a_limited_history(scene):
    model, data = scene
    graph = ForceGraph(model, data)
    for _ in range(round(11 / model.opt.timestep)):
        data.time += model.opt.timestep
        graph.record()
    for _, figure in graph.figures(mujoco.MjrRect(0, 0, 1000, 800)):
        assert figure.linepnt[0] == 500
        assert figure.linedata[0, 0] == pytest.approx(-9.98)
