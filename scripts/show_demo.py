"""Look inside one recorded demo: list its arrays and save both camera views as a GIF.

    .venv/bin/python scripts/show_demo.py data/ball_pickups/demo_0000.npz
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from hdr.sim.scene import REPO_ROOT

FRAMES_PER_SECOND = 10

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("demo", type=Path)
args = parser.parse_args()

demo = np.load(args.demo)
print(f"{'array':20s} {'shape':22s} first row")
for name in demo.files:
    values = demo[name]
    first = "(picture)" if name.endswith("_image") else np.array2string(
        values[0] if values.ndim else values, precision=3, suppress_small=True, threshold=6
    ).replace("\n", "")
    print(f"{name:20s} {str(values.shape):22s} {first}")

print("\nphase   starts at")
for phase in dict.fromkeys(demo["phase"]):
    print(f"{phase:7s} {demo['time'][np.argmax(demo['phase'] == phase)]:.2f} s")

every = round(1 / FRAMES_PER_SECOND / (demo["time"][1] - demo["time"][0]))
pictures = np.concatenate([demo["wrist_image"], demo["third_person_image"]], axis=2)[::every]
frames = [Image.fromarray(p).resize((p.shape[1] * 3, p.shape[0] * 3)) for p in pictures]
path = REPO_ROOT / "outputs" / f"{args.demo.stem}.gif"
path.parent.mkdir(exist_ok=True)
frames[0].save(path, save_all=True, append_images=frames[1:], duration=1000 // FRAMES_PER_SECOND, loop=0)
print(f"\nSaved {path} (wrist camera left, fixed camera right)")
