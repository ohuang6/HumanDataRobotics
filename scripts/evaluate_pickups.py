"""How often does the robot pick up a random object from a random place?

    .venv/bin/python scripts/evaluate_pickups.py trained   # objects it learned from
    .venv/bin/python scripts/evaluate_pickups.py any       # any object: those, and ones it has never seen

Each try puts one object on the table, at a random place and turned at random. It lies like in the videos:
    trained   the object and the side it lies on come from a random one of the pickups that our gripper can copy
    any       a random kind of object, on a side it had in those videos. If it was in none of them, on any
              side where the jaws fit around it from above, like in all but one of the videos
The robot finds it with its own depth cameras. It counts if the object stays 10 cm up, in the hand, for a second.
The same --seed gives the same tries, so two policies can be compared fairly.

"Any" is every scan we have that is solid and whose shortest side fits between the jaws. Run prepare_scans.py first.
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from hdr.learn.any_object import Start, load_weights, put_down, try_pickup
from hdr.learn.points import PointPolicy
from hdr.sim.scans import HOLLOW, MORE_SCANS, SCANS, load_scan
from hdr.sim.scene import FINGER_OPEN, find_data, scan_item

WORKERS = 5


def pickups(saved) -> list[tuple[str, tuple[int]]]:
    """The object of every pickup the robot may begin like, and which side of its box pointed up."""
    begun = [start[1] for start in saved["starts"]]
    return [(name, (int(box[2, :3].abs().argmax()),)) for name, box, _ in saved["boxes"] if any(torch.equal(box, b) for b in begun)]


def learned_from(saved) -> list[str]:
    """The kinds of objects it was shown. Older files do not say, but those policies only saw the pickups above."""
    return saved.get("learned") or sorted({name for name, _ in pickups(saved)})


def fitting_sides(sizes) -> tuple[int, ...]:
    """The sides that can point up while the jaws still fit around the object from above."""
    return tuple(up for up in range(3) if np.delete(sizes, up).min() < 2 * FINGER_OPEN)


def every_kind(saved) -> list[tuple[str, tuple[int, ...]]]:
    """Every solid scanned object that fits between the open jaws, with the sides it may lie on."""
    kinds = [kind for kind in (*SCANS, *MORE_SCANS) if kind not in HOLLOW]
    missing = [kind for kind in kinds if not scan_item(kind).scan.exists()]
    if missing:
        raise SystemExit(f"no scan of {', '.join(missing)}. Run scripts/prepare_scans.py first.")
    ups = {kind: fitting_sides(load_scan(scan_item(kind).scan)[2]) for kind in kinds}
    seen = pickups(saved)
    ups |= {kind: tuple(up for name, (up,) in seen if name == kind) for kind, _ in seen}
    return sorted((kind, sides) for kind, sides in ups.items() if sides)


def start_worker(path) -> None:
    global policy, starts
    os.nice(10)  # let other apps go first
    torch.set_num_threads(1)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    policy = load_weights(saved["weights"])
    pairs = zip(saved["starts"].numpy(), saved["sizes"].numpy(), strict=True)
    starts = [Start(gripper, box, sizes) for (gripper, box), sizes in pairs]


def attempt(job) -> tuple[str, bool]:
    choices, seed, number = job
    from hdr.vision.depth_box import BoxFinder

    rng = np.random.default_rng([seed, number])
    kind, ups = choices[rng.integers(len(choices))]
    item = scan_item(kind)
    test = put_down(item, load_scan(item.scan)[2], rng, ups)

    def make_finder(model):
        return BoxFinder(model, depth_noise=0.01, seed=number, fixed_camera=isinstance(policy, PointPolicy))

    return kind, try_pickup(policy, starts, test, number, make_finder, item, shift=0) != "missed"


def rate(worked) -> str:
    """With the margin that luck in the tries explains, 19 times out of 20."""
    share = np.mean(worked)
    return f"{100 * share:3.0f}%  ({sum(worked)} of {len(worked)}, give or take {100 * 1.96 * np.sqrt(share * (1 - share) / len(worked)):.0f}%)"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("objects", choices=("trained", "any"))
    parser.add_argument("--tries", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--policy", type=Path, default=find_data("policies/points.pt"))
    parser.add_argument("--details", action="store_true", help="also show every kind of object")
    args = parser.parse_args()

    saved = torch.load(args.policy, map_location="cpu", weights_only=True)
    known, choices = learned_from(saved), pickups(saved) if args.objects == "trained" else every_kind(saved)
    kinds = sorted({kind for kind, _ in choices})
    print(f"{args.tries} tries with {len(kinds)} kinds of objects, {len({*known} & {*kinds})} of them trained on", flush=True)
    with ProcessPoolExecutor(WORKERS, initializer=start_worker, initargs=(args.policy,)) as pool:
        results = list(pool.map(attempt, [(choices, args.seed, i) for i in range(args.tries)], chunksize=2))

    print(f"\nPicked up       {rate([ok for _, ok in results])}")
    if args.objects == "any":
        for title, wanted in (("  trained on", True), ("  never seen", False)):
            if worked := [ok for kind, ok in results if (kind in known) == wanted]:
                print(f"{title:15s} {rate(worked)}")
    if args.details:
        print()
        for kind in kinds:
            if worked := [ok for name, ok in results if name == kind]:
                print(f"  {kind:22s} {sum(worked)} of {len(worked)}" + ("" if kind in known else "   never seen"))
