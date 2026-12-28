"""Train one policy on people picking up different objects, then test it on objects it has never seen.

    .venv/bin/python scripts/train_any_object.py           # tested with the robot's own depth sensor
    .venv/bin/python scripts/train_any_object.py --saved   # test the saved policy again, without training
    .venv/bin/python scripts/train_any_object.py --exact   # cheating but quick: the simulator says where the box is
    .venv/bin/python scripts/train_any_object.py --all     # learn from every object, for try_any_object.py
    .venv/bin/python scripts/train_any_object.py --hold-out "banana" "tuna can"   # test on other objects

Run follow_picked_objects.py first. It learns from what the videos show and nothing else.
The test uses 3D scans of the real objects (prepare_scans.py), lying the way the person found them.
The robot wraps its own box around what its depth sensor sees. The names are only used to
choose which objects to hold out, and which scan to test with.
"""

import argparse
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from hdr.data.dexycb import DEXYCB, picked_object, picked_poses
from hdr.learn.any_object import Lesson, Start, make_lesson, practice, try_pickup
from hdr.learn.can import AHEAD, HORIZON
from hdr.learn.state import BOX_STATE_SIZE, StatePolicy, train
from hdr.retarget.hand_to_gripper import ROBOT_FROM_TABLE
from hdr.sim.scans import load_scan
from hdr.sim.scene import REPO_ROOT, scan_item
from hdr.vision.picked import PICKUPS, load_pickup

WORKERS = 4
HELD_OUT = ("sugar box", "potted meat can", "marker")
SAVED = REPO_ROOT / "data/policies/any_object.pt"
ALL, COPY = (REPO_ROOT / folder / "policies/all_objects.pt" for folder in ("data", "data_copy"))


def study(folder: Path) -> tuple[str, Lesson | None, Start]:
    name = picked_object(folder)[1]
    return name, make_lesson(*load_pickup(folder)), real_start(folder, name)


def real_start(folder: Path, name: str) -> Start:
    """The answer key: how the real object lay before the person came. Only used to test."""
    points, box, sizes = load_scan(scan_item(name).scan)
    pose = ROBOT_FROM_TABLE @ picked_poses(folder)[0]
    pose[2, 3] -= (points @ pose[2, :3] + pose[2, 3]).min()  # resting on our table
    return Start(np.eye(4), pose @ box, sizes)


def fit(job) -> dict:
    lessons, seed = job
    torch.set_num_threads(1)
    return train([lesson.motion for lesson in lessons], AHEAD, nudges=20, steps=5000, seed=seed).state_dict()


def _policy(weights) -> StatePolicy:
    torch.set_num_threads(1)
    policy = StatePolicy(size=BOX_STATE_SIZE)
    policy.load_state_dict(weights)
    return policy.eval()


def works(job) -> bool:
    weights, lesson = job
    return practice(_policy(weights), lesson.start)


def attempt(job) -> str:
    weights, starts, name, test, number, camera = job

    def make_finder(model):
        from hdr.vision.depth_box import BoxFinder

        return BoxFinder(model, depth_noise=0.01, seed=number)

    return try_pickup(_policy(weights), starts, test, number, make_finder if camera else None, scan_item(name))


def save(path: Path, weights: dict, starts: list[Start], lessons: list[tuple[str, Lesson]]) -> None:
    """`lessons` are only kept so that try_any_object.py has some boxes to put on the table."""
    poses = torch.as_tensor(np.array([(s.gripper, s.box) for s in starts]).reshape(-1, 2, 4, 4))
    sizes = torch.as_tensor(np.array([s.sizes for s in starts]).reshape(-1, 3))
    path.parent.mkdir(parents=True, exist_ok=True)
    boxes = [(name, torch.as_tensor(lesson.start.box), torch.as_tensor(lesson.start.sizes)) for name, lesson in lessons]
    torch.save({"weights": weights, "starts": poses, "sizes": sizes, "horizon": HORIZON, "boxes": boxes}, path)


def load(path: Path) -> tuple[dict, list[Start]]:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    pairs = zip(saved["starts"].numpy(), saved["sizes"].numpy(), strict=True)
    return saved["weights"], [Start(gripper, box, sizes) for (gripper, box), sizes in pairs]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tries", type=int, default=2, help="attempts at each pickup's box")
    parser.add_argument("--seeds", type=int, default=1, help="how many times to train")
    parser.add_argument("--hold-out", nargs="+", default=HELD_OUT, metavar="NAME", help="objects to test on but not learn from")
    parser.add_argument("--exact", action="store_true", help="cheat: the simulator tells the robot where the box is")
    parser.add_argument("--saved", action="store_true", help="test the policy in --out instead of training a new one")
    parser.add_argument("--out", type=Path, default=SAVED)
    parser.add_argument("--all", action="store_true", help=f"hold nothing out, and save to {ALL.name}")
    args = parser.parse_args()
    if args.all:
        args.hold_out, args.out = (), ALL

    folders = [f.parent for f in sorted(DEXYCB.glob("*-subject-*/*/meta.yml")) if (PICKUPS / f"{f.parent.name}.npz").exists()]
    if not folders:
        parser.error("no pickups found in data/pickups. Is the SSD plugged in?")
    gently = {"initializer": os.nice, "initargs": (10,)}  # let other apps go first
    with ProcessPoolExecutor(WORKERS, **gently) as pool:
        found = [(name, lesson, test) for name, lesson, test in pool.map(study, folders, chunksize=4) if lesson]
        lessons, tests = [(name, lesson) for name, lesson, _ in found], [(name, test) for name, _, test in found]
        known = [lesson for name, lesson in lessons if name not in args.hold_out]
        print(f"learning from {len(known)} pickups of {len({n for n, _ in lessons} - set(args.hold_out))} objects", flush=True)

        policies = [load(args.out)] if args.saved else []
        for seed, weights in enumerate(pool.map(fit, [(known, seed) for seed in range(0 if args.saved else args.seeds)])):
            good = list(pool.map(works, [(weights, lesson) for lesson in known]))
            starts = [lesson.start for lesson, ok in zip(known, good, strict=True) if ok]
            print(f"training run {seed}: {len(starts)} starts worked in practice", flush=True)
            policies.append((weights, starts))
        if not args.saved:
            save(args.out, *policies[0], lessons)
            if args.out == ALL:  # keep the copy used without the SSD up to date
                COPY.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(ALL, COPY)

    jobs = [(w, s, *test, i, not args.exact) for w, s in policies for test in tests for i in range(args.tries)]
    with ProcessPoolExecutor(WORKERS, **gently) as pool:
        results = np.array(list(pool.map(attempt, jobs, chunksize=2))).reshape(len(policies), len(lessons), args.tries)

    names = np.array([name for name, _ in lessons])
    found = "told where it is by the simulator" if args.exact else "found with the robot's own depth sensor"
    print(f"\nPickups of real objects in new places, {found}")
    for title, objects in (
        ("Objects it learned from", sorted(set(names) - set(args.hold_out))),
        ("Objects it has never seen", [n for n in args.hold_out if n in names]),
    ):
        for name in (*objects, None) if objects else ():
            got = results[:, np.isin(names, objects) if name is None else names == name]
            clean, knocked = (got == "clean").sum(), (got == "knocked").sum()
            print(f"  {name or title:26s} {clean} clean + {knocked} after knocking it = {clean + knocked} of {got.size}")
