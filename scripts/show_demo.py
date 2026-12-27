"""Look inside one recorded demo: list its arrays and save its pictures as a GIF.

    .venv/bin/python scripts/show_demo.py data/ball_pickups/demo_0000.npz
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from hdr.sim.scene import REPO_ROOT

FRAMES_PER_SECOND = 10
FAR = 0.7  # metres; anything farther is black in the depth picture

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("demo", type=Path)
args = parser.parse_args()

demo = np.load(args.demo)
print(f"{'array':20s} {'shape':22s} first row")
for name in demo.files:
    values = demo[name]
    first = "(picture)" if name.endswith(("_image", "_depth")) else np.array2string(
        values[0] if values.ndim else values, precision=3, suppress_small=True, threshold=6
    ).replace("\n", "")
    print(f"{name:20s} {str(values.shape):22s} {first}")

print("\nphase   starts at")
for phase in dict.fromkeys(demo["phase"]):
    print(f"{phase:7s} {demo['time'][np.argmax(demo['phase'] == phase)]:.2f} s")

every = round(1 / FRAMES_PER_SECOND / (demo["time"][1] - demo["time"][0]))
views = {"wrist color": demo["wrist_image"][::every]}
if "wrist_depth" in demo.files:  # demos recorded before the depth sensor was added do not have it
    nearness = 1 - np.clip(demo["wrist_depth"][::every] / (FAR * 1000), 0, 1)
    views["wrist depth (bright is near)"] = np.repeat((nearness * 255).astype(np.uint8)[..., None], 3, axis=3)
if "third_person_image" in demo.files:
    views["fixed camera"] = demo["third_person_image"][::every]
pictures = np.concatenate(list(views.values()), axis=2)
frames = [Image.fromarray(p).resize((p.shape[1] * 3, p.shape[0] * 3)) for p in pictures]
path = REPO_ROOT / "outputs" / f"{args.demo.stem}.gif"
path.parent.mkdir(exist_ok=True)
frames[0].save(path, save_all=True, append_images=frames[1:], duration=1000 // FRAMES_PER_SECOND, loop=0)
print(f"\nSaved {path}, left to right: {', '.join(views)}")
