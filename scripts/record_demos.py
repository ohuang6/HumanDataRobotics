"""Record scripted ball pickups, with the ball somewhere random each time.

    .venv/bin/python scripts/record_demos.py --count 200

Demo number i always starts the same way for a given --seed. Failed pickups are saved too, with
success = False, so nothing is hidden. What each file holds is described in src/hdr/data/demos.py.
"""

import argparse
import multiprocessing
from pathlib import Path

import mujoco
import numpy as np

from hdr.data.demos import record_demo
from hdr.sim.scene import REPO_ROOT, build_model
from hdr.sim.sensors import IMAGE_HEIGHT, IMAGE_WIDTH


def start_worker() -> None:
    global model, renderer
    model = build_model()
    renderer = mujoco.Renderer(model, height=IMAGE_HEIGHT, width=IMAGE_WIDTH)


def record(job: tuple[int, int, Path, bool]) -> tuple[int, bool, np.ndarray]:
    seed, index, folder, fixed_camera = job
    demo = record_demo(model, renderer, [seed, index], fixed_camera)
    np.savez_compressed(folder / f"demo_{index:04d}.npz", **demo)
    return index, bool(demo["success"]), demo["ball_position"][0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=200, help="how many pickups to record")
    parser.add_argument("--seed", type=int, default=0, help="change this to get different ball positions")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "data/ball_pickups", help="folder to create")
    parser.add_argument("--workers", type=int, default=8, help="simulations to run at once")
    parser.add_argument("--fixed-camera", action="store_true", help="also record the fixed camera on the scene")
    args = parser.parse_args()

    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"{args.out} already has files in it. Choose another --out, or move it first.")
    args.out.mkdir(parents=True, exist_ok=True)

    successes = 0
    jobs = [(args.seed, i, args.out, args.fixed_camera) for i in range(args.count)]
    with multiprocessing.get_context("spawn").Pool(args.workers, start_worker) as pool:
        for done, (index, success, ball) in enumerate(pool.imap_unordered(record, jobs), start=1):
            successes += success
            if not success:
                print(f"\ndemo {index} failed, ball at ({ball[0]:.3f}, {ball[1]:.3f})")
            print(f"\r{done}/{args.count} recorded, {successes} successful", end="", flush=True)
    size = sum(f.stat().st_size for f in args.out.iterdir()) / 1e6
    print(f"\nSaved to {args.out} ({size:.0f} MB)")
