"""Train one policy on people picking up different objects, then test it on objects it has never seen.

    .venv/bin/python scripts/train_any_object.py           # the policy sees the object's points and decides when to grip
    .venv/bin/python scripts/train_any_object.py --saved   # test the saved policy again, without training
    .venv/bin/python scripts/train_any_object.py --all --seeds 3   # learn from every object, for try_any_object.py
    .venv/bin/python scripts/train_any_object.py --hold-out "banana" "tuna can"   # test on other objects
    .venv/bin/python scripts/train_any_object.py --box     # the older policy, which sees a box around the object instead
    .venv/bin/python scripts/train_any_object.py --box --exact   # cheating but quick: the simulator says where the box is

Run follow_picked_objects.py first. It learns from what the videos show and nothing else: from every pickup, also
the ones that our gripper cannot copy. Those are not used to begin from, or to test with. The box policy leaves them out.
The test uses 3D scans of the real objects (prepare_scans.py), lying the way the person found them.
The robot finds the object with its depth cameras: the wrist one, and for the points also the fixed one.
The names are only used to choose which objects to hold out, and which scan to test with.
Training runs differ by luck. With more than one, the run that lifts the objects it learned from most often is saved.
"""

import argparse
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from hdr.data.dexycb import DEXYCB, picked_object, picked_poses
from hdr.learn.any_object import Lesson, Start, load_weights, make_lesson, practice, try_pickup
from hdr.learn.can import AHEAD
from hdr.learn.points import PointPolicy, train_on_points
from hdr.learn.state import train
from hdr.retarget.hand_to_gripper import ROBOT_FROM_TABLE
from hdr.sim.scans import load_scan
from hdr.sim.scene import REPO_ROOT, scan_item
from hdr.vision.clouds import load_cloud
from hdr.vision.picked import PICKUPS, load_pickup

WORKERS = 4
HELD_OUT = ("sugar box", "potted meat can", "marker")
POLICIES, COPIES = REPO_ROOT / "data/policies", REPO_ROOT / "data_copy/policies"


def file_name(box: bool, everything: bool) -> str:
    """try_any_object.py uses the ones that learned from everything."""
    if box:
        return "all_objects.pt" if everything else "any_object.pt"
    return "points.pt" if everything else "points_held_out.pt"


def study(folder: Path) -> tuple[str, Lesson | None, np.ndarray, Start]:
    name, cloud = picked_object(folder)[1], load_cloud(folder)
    return name, make_lesson(*load_pickup(folder), cloud), cloud, real_start(folder, name)


def real_start(folder: Path, name: str) -> Start:
    """The answer key: how the real object lay before the person came. Only used to test."""
    points, box, sizes = load_scan(scan_item(name).scan)
    pose = ROBOT_FROM_TABLE @ picked_poses(folder)[0]
    pose[2, 3] -= (points @ pose[2, :3] + pose[2, 3]).min()  # resting on our table
    return Start(np.eye(4), pose @ box, sizes)


def fit(job) -> dict:
    lessons, clouds, seed, box = job
    torch.set_num_threads(1)
    motions = [lesson.motion for lesson in lessons]
    policy = train(motions, AHEAD, nudges=20, steps=5000, seed=seed) if box else train_on_points(motions, clouds, AHEAD, seed=seed)
    return policy.state_dict()


def _policy(weights):
    torch.set_num_threads(1)
    return load_weights(weights)


def works(job) -> bool:
    weights, lesson = job
    return practice(_policy(weights), lesson.start)


def attempt(job) -> str:
    weights, starts, name, test, number, camera = job
    policy = _policy(weights)

    def make_finder(model):
        from hdr.vision.depth_box import BoxFinder

        return BoxFinder(model, depth_noise=0.01, seed=number, fixed_camera=isinstance(policy, PointPolicy))

    return try_pickup(policy, starts, test, number, make_finder if camera else None, scan_item(name))


def save(path: Path, weights: dict, starts: list[Start], lessons: list[tuple[str, Lesson]], learned: list[str]) -> None:
    """`lessons` say how objects lay in the videos, for trying and testing. `learned` are the kinds of objects it was shown."""
    poses = torch.as_tensor(np.array([(s.gripper, s.box) for s in starts]).reshape(-1, 2, 4, 4))
    sizes = torch.as_tensor(np.array([s.sizes for s in starts]).reshape(-1, 3))
    path.parent.mkdir(parents=True, exist_ok=True)
    boxes = [(name, torch.as_tensor(lesson.start.box), torch.as_tensor(lesson.start.sizes)) for name, lesson in lessons]
    torch.save({"weights": weights, "starts": poses, "sizes": sizes, "boxes": boxes, "learned": learned}, path)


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
    parser.add_argument("--saved", action="store_true", help="test the saved policy instead of training a new one")
    parser.add_argument("--out", type=Path, help="where to save the policy")
    parser.add_argument("--all", action="store_true", help="hold nothing out, and save where try_any_object.py looks")
    parser.add_argument("--box", action="store_true", help="train the older policy, which sees a box around the object")
    args = parser.parse_args()
    if args.exact and not args.box:
        parser.error("--exact needs --box: only the older policy can be told where the object is")
    if args.all:
        args.hold_out = ()
    out = args.out or POLICIES / file_name(args.box, args.all)

    folders = [f.parent for f in sorted(DEXYCB.glob("*-subject-*/*/meta.yml")) if (PICKUPS / f"{f.parent.name}.npz").exists()]
    if not folders:
        parser.error("no pickups found in data/pickups. Is the SSD plugged in?")
    gently = {"initializer": os.nice, "initargs": (10,)}  # let other apps go first
    with ProcessPoolExecutor(WORKERS, **gently) as pool:
        found = [row for row in pool.map(study, folders, chunksize=4) if row[1]]
        copied = [row for row in found if row[1].copied]
        lessons, tests = [(name, lesson) for name, lesson, _, _ in copied], [(name, test) for name, *_, test in copied]
        shown = [row for row in (copied if args.box else found) if row[0] not in args.hold_out]
        known, clouds, learned = [row[1] for row in shown], [row[2] for row in shown], sorted({row[0] for row in shown})
        print(f"learning from {len(known)} pickups of {len(learned)} objects", flush=True)

        policies = [load(out)] if args.saved else []
        for seed, weights in enumerate(pool.map(fit, [(known, clouds, seed, args.box) for seed in range(0 if args.saved else args.seeds)])):
            starts = [lesson.start for lesson in known if lesson.copied]
            if args.box:
                good = list(pool.map(works, [(weights, lesson) for lesson in known]))
                starts = [start for start, ok in zip(starts, good, strict=True) if ok]
            print(f"training run {seed} is done, with {len(starts)} ways to start", flush=True)
            policies.append((weights, starts))

    jobs = [(w, s, *test, i, not args.exact) for w, s in policies for test in tests for i in range(args.tries)]
    with ProcessPoolExecutor(WORKERS, **gently) as pool:
        results = np.array(list(pool.map(attempt, jobs, chunksize=2))).reshape(len(policies), len(lessons), args.tries)

    names = np.array([name for name, _ in lessons])
    if not args.saved:
        lifted = (results[:, ~np.isin(names, args.hold_out)] != "missed").sum(axis=(1, 2))
        print(f"lifted by each training run, of the objects it learned from: {lifted.tolist()}")
        save(out, *policies[lifted.argmax()], lessons, learned)
        if args.all and not args.out:  # keep the copy used without the SSD up to date
            COPIES.mkdir(parents=True, exist_ok=True)
            shutil.copy(out, COPIES)
    found = "told where it is by the simulator" if args.exact else "found with the robot's own depth cameras"
    print(f"\nPickups of real objects in new places, {found}")
    for title, objects in (
        ("Objects it learned from", sorted(set(names) - set(args.hold_out))),
        ("Objects it has never seen", [n for n in args.hold_out if n in names]),
    ):
        for name in (*objects, None) if objects else ():
            got = results[:, np.isin(names, objects) if name is None else names == name]
            clean, knocked = (got == "clean").sum(), (got == "knocked").sum()
            print(f"  {name or title:26s} {clean} clean + {knocked} after knocking it = {clean + knocked} of {got.size}")
