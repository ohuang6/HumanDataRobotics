"""Turn recorded demos into training labels.

    .venv/bin/python scripts/label_demos.py

Writes one small file with an action for every row of every successful demo. The pictures stay in
the demo files: `demo` and `row` say which picture each action belongs to. What an action means is
described in src/hdr/data/labels.py.
"""

import argparse
from pathlib import Path

import numpy as np

from hdr.data.labels import ACTION_NAMES, HORIZON, label_demo
from hdr.sim.scene import REPO_ROOT

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--demos", type=Path, default=REPO_ROOT / "data/ball_pickups")
parser.add_argument("--horizon", type=float, default=HORIZON, help="seconds each action looks ahead")
parser.add_argument("--out", type=Path, help="default: data/labels/<demos>_<horizon>ms.npz")
args = parser.parse_args()
out = args.out or REPO_ROOT / f"data/labels/{args.demos.name}_{args.horizon * 1000:.0f}ms.npz"

paths = sorted(args.demos.glob("demo_*.npz"))
if not paths:
    parser.error(f"no demos in {args.demos}. Run scripts/record_demos.py first.")

names, demo_numbers, rows, actions = [], [], [], []
for path in paths:
    with np.load(path) as demo:
        if not demo["success"]:
            print(f"skipping {path.name}: the pickup failed")
            continue
        action = label_demo(demo, args.horizon)
    demo_numbers.append(np.full(len(action), len(names)))
    rows.append(np.arange(len(action)))
    actions.append(action)
    names.append(path.name)
if not names:
    parser.error("none of the demos succeeded")

action = np.concatenate(actions).astype(np.float32)
out.parent.mkdir(parents=True, exist_ok=True)
np.savez(
    out,
    action=action,
    demo=np.concatenate(demo_numbers),
    row=np.concatenate(rows),
    demo_files=np.array(names),
    horizon=args.horizon,
)

print(f"{len(action)} labels from {len(names)} demos, each looking {args.horizon * 1000:.0f} ms ahead\n")
print("in mm      lowest   average   highest")
for name, values in zip(ACTION_NAMES, action.T * 1000, strict=True):
    print(f"{name:8s} {values.min():8.1f} {values.mean():9.1f} {values.max():9.1f}")
print(f"\nSaved to {out}")
