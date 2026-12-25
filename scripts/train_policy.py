"""Train the wrist-camera policy to copy the expert.

    .venv/bin/python scripts/train_policy.py

Whole demos are held back for checking, because neighbouring frames of one demo are nearly the
same picture. The version that does best on the held-back demos is saved.
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn

from hdr.learn.model import WristPolicy
from hdr.sim.scene import REPO_ROOT

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--demos", type=Path, default=REPO_ROOT / "data/ball_pickups")
parser.add_argument("--labels", type=Path, default=REPO_ROOT / "data/labels/ball_pickups_200ms.npz")
parser.add_argument("--out", type=Path, default=REPO_ROOT / "data/policies/bc_v1.pt")
parser.add_argument("--epochs", type=int, default=15, help="times to go through all the data")
parser.add_argument("--held-back", type=int, default=20, help="demos kept out of training")
parser.add_argument("--batch", type=int, default=256)
parser.add_argument("--learning-rate", type=float, default=1e-3)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

torch.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)
device = "mps" if torch.backends.mps.is_available() else "cpu"


def wrist_images(name: str) -> np.ndarray:
    with np.load(args.demos / name) as demo:
        return demo["wrist_image"]


labels = np.load(args.labels)
start = time.time()
with ThreadPoolExecutor(8) as pool:
    images = torch.from_numpy(np.concatenate(list(pool.map(wrist_images, labels["demo_files"]))))
actions = torch.from_numpy(labels["action"])
assert len(images) == len(actions), "the labels do not match the demos; run label_demos.py again"

held_back = rng.permutation(len(labels["demo_files"]))[: args.held_back]
is_check = np.isin(labels["demo"], held_back)
train, check = np.flatnonzero(~is_check), np.flatnonzero(is_check)
print(f"{len(train)} training and {len(check)} checking pictures, loaded in {time.time() - start:.0f} s. Using {device}.")

policy = WristPolicy(actions[train].mean(0), actions[train].std(0)).to(device)
optimizer = torch.optim.AdamW(policy.parameters(), lr=args.learning_rate, weight_decay=1e-4)
steps = args.epochs * (len(train) // args.batch)
schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.learning_rate, total_steps=steps)


def normalised(rows) -> torch.Tensor:
    return (actions[rows].to(device) - policy.action_mean) / policy.action_std


def check_policy() -> tuple[float, np.ndarray]:
    """Loss on the held-back demos, and the average error of each action number in mm."""
    policy.eval()
    with torch.inference_mode():
        predicted = torch.cat([policy(images[rows].to(device)) for rows in np.array_split(check, len(check) // 512 + 1)])
        error = predicted - normalised(check)
        return error.square().mean().item(), (error.abs().mean(0) * policy.action_std).cpu().numpy() * 1000


best_loss, best_weights = float("inf"), None
print("epoch  train loss  check loss   average error (mm):  dx    dy    dz  opening")
for epoch in range(1, args.epochs + 1):
    policy.train()
    total, batches = 0.0, len(train) // args.batch
    for rows in rng.permutation(train)[: batches * args.batch].reshape(batches, args.batch):
        loss = nn.functional.mse_loss(policy(images[rows].to(device)), normalised(rows))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        total += loss.detach()
    check_loss, error = check_policy()
    if check_loss < best_loss:
        best_loss = check_loss
        best_weights = {name: value.cpu().clone() for name, value in policy.state_dict().items()}
    print(f"{epoch:5d}  {total.item() / batches:10.4f}  {check_loss:10.4f}   {'':19s}" + " ".join(f"{e:5.1f}" for e in error), flush=True)

args.out.parent.mkdir(parents=True, exist_ok=True)
torch.save({"weights": best_weights, "horizon": float(labels["horizon"]), "check_loss": best_loss}, args.out)
print(f"Saved {args.out} after {time.time() - start:.0f} s")
