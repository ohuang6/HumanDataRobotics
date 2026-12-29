import sys

import numpy as np
import pytest
import torch

from hdr.learn.any_object import PLACES, put_down
from hdr.sim.scans import HOLLOW, MORE_SCANS, SCANS, load_scan
from hdr.sim.scene import REPO_ROOT, scan_item

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from evaluate_pickups import every_kind, fitting_sides, learned_from, pickups, rate  # noqa: E402

STANDING = torch.tensor([[0.0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1]])  # its longest side points down or up
OTHER = STANDING.clone()
OTHER[0, 3] = 0.1
SAVED = {
    "boxes": [("foam brick", STANDING, None), ("foam brick", OTHER, None), ("marker", torch.eye(4), None)],
    "starts": torch.stack([torch.stack([torch.eye(4), box]) for box in (STANDING, OTHER)]),
}
needs_scans = pytest.mark.skipif(
    not all(scan_item(kind).scan.exists() for kind in (*SCANS, *MORE_SCANS)), reason="see scripts/prepare_scans.py"
)


@needs_scans
@pytest.mark.parametrize("kind", ["foam brick", "tennis ball", "hammer"])
def test_things_are_put_down_at_random_but_the_same_way_for_the_same_seed(kind):
    item = scan_item(kind)
    points, box, sizes = load_scan(item.scan)
    first, again, other = (put_down(item, sizes, np.random.default_rng(seed)).box for seed in (1, 1, 2))
    np.testing.assert_array_equal(first, again)
    assert np.abs(first - other).max() > 0.01
    for pose in (first, other):
        assert (pose[:2, 3] > PLACES[0]).all() and (pose[:2, 3] < PLACES[1]).all()
        lowest = ((points - box[:3, 3]) @ box[:3, :3] @ pose[2, :3] + pose[2, 3]).min()
        assert lowest == pytest.approx(0, abs=2e-3)  # it rests on the table


@needs_scans
def test_only_things_the_jaws_can_go_around():
    kinds = dict(every_kind(SAVED))
    assert {"foam brick", "tennis ball", "hammer"} <= set(kinds)
    assert not {"master chef can", "softball", *HOLLOW} & set(kinds)
    assert kinds["foam brick"] == (0, 0)  # like in its two videos
    assert kinds["cracker box"] == (0, 1)  # in none of them, and too wide when it lies flat


@needs_scans
def test_an_object_lies_on_the_side_it_is_told_to():
    item = scan_item("cracker box")
    for up in range(3):
        box = put_down(item, load_scan(item.scan)[2], np.random.default_rng(3), (up,)).box
        assert box[2, up] == pytest.approx(1, abs=0.01)


def test_fitting_sides():
    assert fitting_sides([0.2, 0.16, 0.07]) == (0, 1)
    assert fitting_sides([0.1, 0.07, 0.07]) == (0, 1, 2)
    assert fitting_sides([0.1, 0.09, 0.09]) == ()


def test_held_out_objects_do_not_count_as_trained_on():
    assert learned_from(SAVED) == ["foam brick"]
    assert learned_from(SAVED | {"learned": ["bowl", "foam brick"]}) == ["bowl", "foam brick"]
    assert pickups(SAVED) == [("foam brick", (0,)), ("foam brick", (0,))]


def test_rate_says_how_sure_it_is():
    assert rate([True] * 50 + [False] * 50) == " 50%  (50 of 100, give or take 10%)"
