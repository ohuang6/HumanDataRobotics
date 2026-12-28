import mujoco
import numpy as np
import pytest

from hdr.sim.scans import SCANS, load_scan, scan_box
from hdr.sim.scene import build_model, scan_item

needs_scans = pytest.mark.skipif(not scan_item("banana").scan.exists(), reason="see scripts/prepare_scans.py")


def test_box_around_a_turned_brick():
    sizes, turn = np.array([0.05, 0.12, 0.08]), 0.4
    turned = np.array([[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0], [0, 0, 1]])
    corners = np.array([[a, b, c] for a in (-0.5, 0.5) for b in (-0.5, 0.5) for c in (-0.5, 0.5)]) * sizes
    pose, found = scan_box(corners @ turned.T + [0.1, 0.2, 0.3])
    np.testing.assert_allclose(found, [0.12, 0.08, 0.05], atol=1e-3)
    np.testing.assert_allclose(pose[:3, 3], [0.1, 0.2, 0.3], atol=1e-9)
    assert abs(pose[:3, 0] @ turned[:, 1]) == pytest.approx(1, abs=1e-4)
    assert np.linalg.det(pose[:3, :3]) == pytest.approx(1)


@needs_scans
@pytest.mark.parametrize("kind", ["banana", "mustard bottle", "power drill"])
def test_a_scanned_object_has_its_real_weight_and_size(kind):
    model = build_model((scan_item(kind),))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert model.body("box").mass[0] == pytest.approx(SCANS[kind][1])
    parts = [i for i in range(model.ngeom) if model.geom_bodyid[i] == model.body("box").id and model.geom_contype[i]]
    corners = []
    for i in parts:
        mesh = model.geom_dataid[i]
        vertices = model.mesh_vert[model.mesh_vertadr[mesh] :][: model.mesh_vertnum[mesh]]
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, model.geom_quat[i])
        corners.append(vertices @ rotation.reshape(3, 3).T + model.geom_pos[i])
    corners = np.concatenate(corners)  # in the body's frame, which is the frame of the box around it
    sizes = load_scan(scan_item(kind).scan)[2]
    np.testing.assert_allclose(corners.max(axis=0), sizes / 2, atol=1e-3)
    np.testing.assert_allclose(corners.min(axis=0), -sizes / 2, atol=1e-3)
