import mujoco
import numpy as np
import pytest
import torch

from hdr.data.demos import record_demo
from hdr.data.labels import label_demo
from hdr.learn.controller import HeldCheck, PolicyController, load_policy
from hdr.learn.model import WristPolicy
from hdr.motion.pickup import place_ball
from hdr.sim.scene import build_model, reset
from hdr.sim.sensors import IMAGE_HEIGHT, IMAGE_WIDTH


@pytest.fixture(scope="module")
def model():
    return build_model()


@pytest.fixture(scope="module")
def renderer(model):
    with mujoco.Renderer(model, height=IMAGE_HEIGHT, width=IMAGE_WIDTH) as renderer:
        yield renderer


def test_saving_and_loading_keeps_the_same_actions(tmp_path):
    policy = WristPolicy(torch.tensor([0.0, 0.0, 0.01, 0.07]), torch.tensor([0.01, 0.01, 0.04, 0.01])).eval()
    torch.save({"weights": policy.state_dict(), "horizon": 0.2}, tmp_path / "p.pt")
    loaded, horizon = load_policy(tmp_path / "p.pt")
    images = torch.randint(0, 256, (3, IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=torch.uint8)
    assert horizon == 0.2
    torch.testing.assert_close(policy.act(images), loaded.act(images))


def test_perfect_actions_through_the_controller_pick_up_the_ball(model, renderer):
    """Checks everything except the network: a stand-in policy reads out the expert's labels."""
    demo = record_demo(model, renderer, seed=1)
    labels = torch.from_numpy(label_demo(demo)[::10])
    looks = []

    class ReadsLabels:
        def act(self, images):
            assert images.shape == (1, IMAGE_HEIGHT, IMAGE_WIDTH, 3)
            looks.append(images)
            return labels[min(len(looks), len(labels)) - 1][None]

    data = mujoco.MjData(model)
    reset(model, data)
    place_ball(model, data, demo["ball_position"][0, :2])
    controller, held, success = PolicyController(model, data, renderer, ReadsLabels(), 0.2), HeldCheck(), False
    while data.time < 10 and not success:
        controller.update(data)
        mujoco.mj_step(model, data)
        success = held.update(data)
    assert success
    assert len(looks) == pytest.approx(data.time / 0.2, abs=1)
    # The first picture must be exactly what the training data has at the start
    np.testing.assert_array_equal(looks[0][0].numpy(), demo["wrist_image"][0])


def test_doing_nothing_is_not_a_success(model):
    data = mujoco.MjData(model)
    reset(model, data)
    assert not any(HeldCheck().update(data) for _ in range(10))
