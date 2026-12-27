"""Let the trained policy pick up the ball from new random places, and count the successes.

    .venv/bin/python scripts/evaluate_policy.py

Success means the ball is held between the fingertips, at least 10 cm off the table, for a second.
"""

import argparse
import multiprocessing
from pathlib import Path

import mujoco
import numpy as np
import torch

from hdr.learn.controller import HeldCheck, PolicyController, load_policy
from hdr.motion.pickup import ball_position, place_ball, random_ball_xy
from hdr.sim.scene import REPO_ROOT, build_model, reset
from hdr.sim.sensors import IMAGE_HEIGHT, IMAGE_WIDTH

TIME_LIMIT = 10.0  # seconds; the expert takes about 5


def start_worker(path) -> None:
    global model, renderer, policy, horizon
    torch.set_num_threads(1)
    model = build_model()
    renderer = mujoco.Renderer(model, height=IMAGE_HEIGHT, width=IMAGE_WIDTH)
    policy, horizon = load_policy(path)


def attempt(seed) -> dict:
    data = mujoco.MjData(model)
    reset(model, data)
    place_ball(model, data, random_ball_xy(np.random.default_rng(seed)))
    controller, held = PolicyController(model, data, renderer, policy, horizon), HeldCheck()
    start, miss, success, highest = ball_position(data), None, False, 0.0
    while data.time < TIME_LIMIT and not success:
        controller.update(data)
        mujoco.mj_step(model, data)
        success = held.update(data)
        highest = max(highest, ball_position(data)[2])
        if miss is None and data.ctrl[7] < 0.035:  # the jaws have started to close
            miss = (data.site("tcp").xpos - ball_position(data)) * 1000
    return {"success": success, "ball": start, "miss": miss, "seconds": data.time, "highest": highest}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", type=Path, default=REPO_ROOT / "data/policies/bc_v1.pt")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1000, help="must differ from the seed used to record demos")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    with multiprocessing.get_context("spawn").Pool(args.workers, start_worker, (args.policy,)) as pool:
        results = pool.map(attempt, [[args.seed, i] for i in range(args.count)], chunksize=2)

    for r in results:
        if not r["success"]:
            x, y, _ = r["ball"]
            how = "never closed the jaws" if r["miss"] is None else "gripper was off by ({:+.0f}, {:+.0f}, {:+.0f}) mm when closing".format(*r["miss"])
            print(f"failed: ball at ({x:.2f}, {y:+.2f}), {how}, ball got to {r['highest'] * 100:.0f} cm")
    wins = [r for r in results if r["success"]]
    print(f"\nPicked up {len(wins)} of {len(results)}")
    if wins:
        print(f"Typical time, including the 1 s hold: {np.median([r['seconds'] for r in wins]):.1f} s")
