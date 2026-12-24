"""Print the pose of every frame on the arm.

Home pose:     .venv/bin/python scripts/show_transforms.py
Other angles:  .venv/bin/python scripts/show_transforms.py 30 0 0 -90 0 90 45   (degrees)
"""

import argparse

import numpy as np

from hdr.kinematics.panda import all_frames
from hdr.sim.scene import HOME_ARM_QPOS

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("degrees", nargs="*", type=float, help="7 joint angles")
args = parser.parse_args()
if len(args.degrees) not in (0, 7):
    parser.error("give all 7 joint angles, or none for the home pose")
q = np.radians(args.degrees) if args.degrees else HOME_ARM_QPOS

np.set_printoptions(precision=3, suppress=True)
print("joint angles (deg):", np.degrees(q).round(1))
for name, T in all_frames(q).items():
    print(f"\nbase -> {name}\n{T + 0.0}")
