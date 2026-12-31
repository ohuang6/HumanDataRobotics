"""How often does the trained robot pick things up, seeing only with its own cameras?

    .venv/bin/python scripts/rl/evaluate.py
    .venv/bin/python scripts/rl/evaluate.py --policy outputs/rl/pickup.pt --tries 200

Three groups: scanned objects it practiced with, ones it has never seen, and made-up flat boxes. Every try has a random object, place, side,
turn and starting pose. If the open fingers do not fit around an object from above, the way it lies, it is "too wide": those
are counted apart, because it takes a trick to pick them up. There is no randomness in its actions. The same --seed gives the same kinds of tries.
"""

import argparse
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import torch

from hdr.rl.env import PickupEnv
from hdr.rl.learner import Learner
from hdr.rl.network import to_robot
from hdr.rl.objects import UNSEEN, seen_kinds

WORKERS = 5


def attempt(job) -> tuple[str, bool, bool]:
    """One try. Each has its own seed, so it does not matter which worker does it."""
    path, kinds, seed = job
    env = PickupEnv(seed, cameras=True, kinds=kinds)
    learner = Learner("cpu")
    learner.load(path)
    (points, gripper), done = env.reset(), False
    while not done:
        (points, gripper), _, done = env.step(to_robot(learner.act(points[None], gripper[None], explore=False)[0]))
    env.finder.renderer.close()
    env.finder.alone_renderer.close()
    return env.thing.kind, env.fits, env.success


def start_worker() -> None:
    os.nice(10)  # let other apps go first
    torch.set_num_threads(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", type=Path, default=Path("outputs/rl/pickup.pt"))
    parser.add_argument("--tries", type=int, default=100, help="for each group")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn"), initializer=start_worker) as pool:
        for group, kinds in (("Objects it practiced with", seen_kinds()), ("Objects it has never seen", UNSEEN), ("Flat boxes", ("flat box",))):
            seeds = range(3_000_000 + args.seed * args.tries, 3_000_000 + (args.seed + 1) * args.tries)
            results = defaultdict(list)
            for kind, fits, success in pool.map(attempt, [(args.policy, kinds, seed) for seed in seeds]):
                results[kind if fits else f"{kind}, too wide"].append(success)
            print(f"\n{group}")
            for label, wide in (("the fingers fit around it", False), ("too wide", True)):
                tries = sum((r for kind, r in results.items() if kind.endswith("too wide") == wide), [])
                if tries:
                    print(f"  {label}: {sum(tries)} of {len(tries)}")
            for kind, tries in sorted(results.items(), key=lambda pair: -sum(pair[1]) / len(pair[1])):
                print(f"    {kind:30s} {sum(tries)} of {len(tries)}")


if __name__ == "__main__":
    main()
