"""Train a state → action policy on the ball demos and count its pickups from new places.

    .venv/bin/python scripts/train_state_policy.py --count 40        # learn from 40 demos
    .venv/bin/python scripts/train_state_policy.py --error 10        # tell it a ball position 10 mm off

The policy gets numbers, not pictures. For now the simulator tells it where the ball is.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
import torch

from hdr.data.demos import LOG_PERIOD, load_motion
from hdr.learn.controller import HeldCheck, StateController
from hdr.learn.state import StatePolicy, train
from hdr.motion.pickup import ball_position, place_ball, random_ball_xy
from hdr.sim.scene import REPO_ROOT, build_model, reset

HORIZON = 0.2  # seconds each action looks ahead
TIME_LIMIT = 10.0
WORKERS = 8


def count_pickups(job) -> int:
    weights, attempts, error = job
    torch.set_num_threads(1)
    policy = StatePolicy()
    policy.load_state_dict(weights)
    model, successes = build_model(), 0
    for attempt in attempts:
        rng = np.random.default_rng([1000, attempt])  # not the seed the demos were recorded with
        data = mujoco.MjData(model)
        reset(model, data)
        place_ball(model, data, random_ball_xy(rng))
        wrong_by = rng.normal(size=3)
        wrong_by *= error / np.linalg.norm(wrong_by)
        controller = StateController(
            model, data, policy.eval(), HORIZON, lambda data, off=wrong_by: (ball_position(data) + off, None)
        )
        held, success = HeldCheck(), False
        while data.time < TIME_LIMIT and not success:
            controller.update(data)
            mujoco.mj_step(model, data)
            success = held.update(data)
        successes += success
    return successes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--demos", type=Path, default=REPO_ROOT / "data/ball_pickups")
    parser.add_argument("--count", type=int, default=40, help="demos to learn from, picked at random")
    parser.add_argument("--error", type=float, default=0, help="mm the ball position is off by, in a random direction")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "data/policies/ball_state.pt")
    args = parser.parse_args()

    paths = sorted(args.demos.glob("demo_*.npz"))
    if not paths:
        parser.error(f"no demos in {args.demos}. Is the SSD plugged in?")
    chosen = np.random.default_rng(args.seed).permutation(len(paths))[: args.count]
    policy = train([load_motion(paths[i]) for i in chosen], round(HORIZON / LOG_PERIOD), seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"weights": policy.state_dict(), "horizon": HORIZON}, args.out)

    jobs = [(policy.state_dict(), range(k, 100, WORKERS), args.error / 1000) for k in range(WORKERS)]
    with ProcessPoolExecutor(WORKERS) as pool:
        print(f"Learned from {len(chosen)} demos. Picked up {sum(pool.map(count_pickups, jobs))} of 100")
