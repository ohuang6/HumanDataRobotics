"""Train a policy on human soup can pickups, then count its pickups with the can in new places.

    .venv/bin/python scripts/train_can_policy.py           # tested with the robot's own camera, about 10 minutes
    .venv/bin/python scripts/train_can_policy.py --saved   # test the saved policy again, without training
    .venv/bin/python scripts/train_can_policy.py --exact   # cheating but quick: the simulator says where the can is

Run scripts/reconstruct_clips.py first: it works out the hand and the can from the videos.
"""

import argparse
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from hdr.data.dexycb import SOUP_CAN, clips_of, model_points
from hdr.learn.can import AHEAD, HORIZON, make_lesson, practice, try_pickup
from hdr.learn.state import StatePolicy, train
from hdr.sim.scene import REPO_ROOT
from hdr.vision.reconstruct import load_seen

WORKERS = 4
SAVED, COPY = (REPO_ROOT / folder / "policies/can.pt" for folder in ("data", "data_copy"))


def study(folder: Path):
    return make_lesson(load_seen(folder), model_points())


def fit(job) -> dict:
    lessons, seed = job
    torch.set_num_threads(1)
    return train([lesson.motion for lesson in lessons], AHEAD, nudges=20, steps=5000, seed=seed).state_dict()


def _policy(weights) -> StatePolicy:
    torch.set_num_threads(1)
    policy = StatePolicy()
    policy.load_state_dict(weights)
    return policy.eval()


def works(job) -> bool:
    weights, lesson = job
    return practice(_policy(weights), lesson)


def attempt(job) -> str:
    weights, starts, lesson, number, cameras = job
    make_finder = None
    if cameras:
        from hdr.vision.live import CanFinder
        from hdr.vision.object_masks import LiveMask

        def make_finder(model):
            radius, half = model.geom("can_0").size[:2]
            return CanFinder(model, radius, 2 * half, LiveMask("a tomato soup can"), depth_noise=0.01, seed=number)

    return try_pickup(_policy(weights), starts, lesson, number, make_finder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tries", type=int, default=64, help="attempts per policy")
    parser.add_argument("--seeds", type=int, default=1, help="how many times to train")
    parser.add_argument("--exact", action="store_true", help="cheat: the simulator tells the robot where the can is")
    parser.add_argument("--saved", action="store_true", help="test the policy in --out instead of training a new one")
    parser.add_argument("--out", type=Path, default=SAVED)
    parser.add_argument("--from-home", action="store_true", help="skip getting ready, to see what it is worth")
    args = parser.parse_args()

    folders = clips_of(SOUP_CAN)
    if not folders:
        parser.error("no DexYCB clips found in data/dexycb. Is the SSD plugged in?")
    with ProcessPoolExecutor(WORKERS) as pool:
        lessons = []
        for folder, lesson in zip(folders, pool.map(study, folders), strict=True):
            print(f"{folder.name}  {'not used: ' + lesson if isinstance(lesson, str) else 'used'}")
            lessons += [] if isinstance(lesson, str) else [lesson]
        if args.saved:
            saved = torch.load(args.out, map_location="cpu", weights_only=True)
            policies = [(saved["weights"], saved["starts"].numpy())]
        else:
            policies = []
            for weights in pool.map(fit, [(lessons, seed) for seed in range(args.seeds)]):
                good = pool.map(works, [(weights, lesson) for lesson in lessons])
                kept = [lesson for lesson, ok in zip(lessons, good, strict=True) if ok]
                print("starts that worked in practice:", ", ".join(lesson.name for lesson in kept) or "none")
                starts = np.array([(lesson.first_pose, lesson.can_start) for lesson in kept]).reshape(-1, 2, 4, 4)
                policies.append((weights, starts))
            args.out.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"weights": policies[0][0], "starts": torch.as_tensor(policies[0][1]), "horizon": HORIZON}, args.out)
            if args.out == SAVED:  # keep the copy used without the SSD up to date
                COPY.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(SAVED, COPY)

    jobs = [
        (weights, starts[:0] if args.from_home else starts, lessons[i % len(lessons)], i, not args.exact)
        for weights, starts in policies
        for i in range(args.tries)
    ]
    # The detector fills the graphics chip on its own, so with cameras only one runs at a time
    with ProcessPoolExecutor(WORKERS if args.exact else 1) as pool:
        results = np.array(list(pool.map(attempt, jobs, chunksize=4 if args.exact else 1))).reshape(len(policies), -1)
    found = "told where the can is by the simulator" if args.exact else "finding the can with its own camera and depth"
    print(f"\nPickups, learned from {len(lessons)} human clips, {found}")

    def count(outcomes) -> str:
        clean, knocked = (outcomes == "clean").sum(), (outcomes == "knocked").sum()
        return f"{clean} clean + {knocked} after knocking the can = {clean + knocked} of {outcomes.size}"

    for seed, row in enumerate(results):
        print(f"training run {seed}: {count(row)}")
    for i, lesson in enumerate(lessons):
        lies = "standing" if abs(lesson.can_start[2, 2]) > 0.7 else "lying"
        print(f"  can {lies:8s} as in {lesson.name}: {count(results[:, i :: len(lessons)])}")
