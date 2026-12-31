"""Teach the robot to pick up all kinds of objects by trying.

    .venv/bin/python scripts/rl/train.py                  # the whole training
    .venv/bin/python scripts/rl/train.py --steps 20000    # a short one, to see that it learns something

Five robots each take a step, and what happened goes in the replay buffer. Then it learns: one update per new step.
Every try has another object, place and starting pose. A line is printed every 5,000 steps. The policy is saved then
too, so stopping early loses little. Afterwards, evaluate.py measures how good it is with its cameras.
"""

import argparse
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from hdr.rl.env import PickupEnv
from hdr.rl.learner import Learner, ReplayBuffer
from hdr.rl.network import ACTIONS, to_robot

ROBOTS = 5
RANDOM_STEPS = 5_000  # at the start, actions are completely random
REPORT = 5_000  # steps between printed lines


def robot(pipe, seed: int) -> None:
    """One robot in its own process: gets an action, sends back what happened, and starts over when a try ends."""
    env = PickupEnv(seed)
    pipe.send(env.reset())
    while (action := pipe.recv()) is not None:
        seen, reward, done = env.step(to_robot(action))
        result = seen, reward, done, env.grabbed, env.success
        pipe.send((*result, env.reset() if done else seen))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=500_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("outputs/rl/pickup.pt"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    learner = Learner("mps" if torch.backends.mps.is_available() else "cpu")
    buffer = ReplayBuffer(seed=args.seed)

    context, pipes = get_context("spawn"), []
    for i in range(ROBOTS):
        ours, theirs = context.Pipe()
        context.Process(target=robot, args=(theirs, 1000 * args.seed + i), daemon=True).start()
        theirs.close()  # so that if the robot crashes, recv() stops with an error instead of waiting forever
        pipes.append(ours)
    seen = [pipe.recv() for pipe in pipes]

    def look():
        return np.stack([points for points, _ in seen]), np.stack([gripper for _, gripper in seen])

    start, tries, scores = time.time(), [], []
    earned, grabbed = np.zeros(ROBOTS), np.zeros(ROBOTS, bool)
    print("  steps  minutes  tries  reward  grabbed  picked up  critic's score  bonus")
    for step in range(ROBOTS, args.steps + 1, ROBOTS):
        # 1. Every robot takes a step
        random = step <= RANDOM_STEPS
        actions = rng.uniform(-1, 1, (ROBOTS, ACTIONS)) if random else learner.act(*look())
        for pipe, action in zip(pipes, actions):
            pipe.send(action)

        # 2. Learn, while the robots are moving
        if not random:
            scores += [learner.update(buffer) for _ in range(ROBOTS)]

        # 3. Remember what happened
        for i, pipe in enumerate(pipes):
            seen_next, reward, done, has_it, success, seen_now = pipe.recv()
            buffer.add(seen[i], actions[i], reward, seen_next, success)
            seen[i] = seen_now
            earned[i] += reward
            grabbed[i] |= has_it
            if done:
                tries.append((earned[i], grabbed[i], success))
                earned[i], grabbed[i] = 0, False

        if step % REPORT == 0:
            reward, grabs, successes = np.mean(tries, axis=0)
            score = torch.stack(scores).mean().item() if scores else 0
            print(
                f"{step:7d}  {(time.time() - start) / 60:7.1f}  {len(tries):5d}  {reward:6.2f}  {grabs:7.0%}"
                f"  {successes:9.0%}  {score:14.2f}  {learner.log_bonus.exp().item():5.3f}",
                flush=True,
            )
            tries, scores = [], []
            learner.save(args.out)
    learner.save(args.out)
    for pipe in pipes:
        pipe.send(None)
    print(f"saved in {args.out}. Next: scripts/rl/evaluate.py")


if __name__ == "__main__":
    main()
