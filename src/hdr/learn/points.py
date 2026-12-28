"""The point cloud version of the policy: it sees the object's points instead of a box around them.

    points     on the object, seen from the gripper (n, 3, metres). Any number, in any order
    gripper    up (3), height, held: the same numbers as in state.py

Nobody tells it where the object's middle is, how it is turned or how big it is. A PointNet
(Qi et al. 2017) looks for what matters: the same small network runs on every point, and for each
of its outputs only the biggest value over all points is kept.

The actions move and turn the gripper like those of state.py, but the last number is not a width. It
is how sure the policy is that it should be gripping, from 0 to 1. To grip is to close until
something stops the jaws, so the width between them is neither predicted nor shown to the policy.
"""

import numpy as np
import torch
from torch import nn

from hdr.learn.state import ACTION_SCALE, ACTION_SIZE, STATE_SCALE, Motion, make_actions, make_states, nudge

GRIPPER = [6, 7, 8, 9, 11]  # where the gripper's own numbers are in a state
SHOWN = 128  # points of the object the policy sees at a time, drawn at random
SUMMARY = 256  # numbers the PointNet turns a cloud into
BATCH = 256  # half of what the box policy uses, with twice the steps: much faster on a Mac's GPU


class PointPolicy(nn.Module):
    """Points and the gripper's own numbers in, 7 numbers out. Scaling is saved with the weights."""

    def __init__(self):
        super().__init__()
        self.each_point = nn.Sequential(
            nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, SUMMARY)
        )
        self.layers = nn.Sequential(
            nn.Linear(SUMMARY + len(GRIPPER), 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, ACTION_SIZE)
        )
        for name, size in (("point", 3), ("gripper", len(GRIPPER)), ("action", ACTION_SIZE)):
            self.register_buffer(f"{name}_mean", torch.zeros(size))
            self.register_buffer(f"{name}_std", torch.ones(size))

    def forward(self, points: torch.Tensor, gripper: torch.Tensor) -> torch.Tensor:
        """(rows, n, 3) and (rows, 5) to actions in units of their typical variation."""
        summary = self.each_point((points - self.point_mean) / self.point_std).amax(dim=1)
        return self.layers(torch.cat([summary, (gripper - self.gripper_mean) / self.gripper_std], dim=1))

    def act(self, points: torch.Tensor, gripper: torch.Tensor) -> torch.Tensor:
        return self(points, gripper) * self.action_std + self.action_mean


def seen_from_gripper(motion: Motion) -> tuple[np.ndarray, np.ndarray]:
    """The turn (rows, 3, 3) and move (rows, 3) that take points on the object from its own frame to the gripper's."""
    x, z = motion.object_axes, motion.short_sides
    objects, grippers = np.stack([x, np.cross(z, x), z], axis=2), motion.grippers[:, :3, :3]
    move = np.einsum("nji,nj->ni", grippers, motion.object_positions - motion.grippers[:, :3, 3])
    return np.einsum("nji,njk->nik", grippers, objects), move


def train_on_points(motions: list[Motion], clouds, ahead: int, nudges: int = 20, steps: int = 10000, seed: int = 0) -> PointPolicy:
    """Like `state.train`, with the same nudged copies. `clouds` has each object's points (n, 3), in its own frame."""
    rng = np.random.default_rng(seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    rows = []
    for which, motion in enumerate(motions):
        for copy in [motion] + [nudge(motion, rng) for _ in range(nudges)]:
            turn, move = seen_from_gripper(copy)
            actions = make_actions(motion, ahead, start=copy.grippers)
            actions[:, 6] = motion.grips
            rows.append((turn, move, make_states(copy)[:, GRIPPER], actions, np.full(len(move), which)))
    turns, moves, grippers, actions = (
        torch.as_tensor(np.concatenate(x), dtype=torch.float32, device=device) for x in list(zip(*rows, strict=True))[:4]
    )
    which = torch.as_tensor(np.concatenate([row[4] for row in rows]), device=device)
    clouds = torch.as_tensor(np.stack(clouds), dtype=torch.float32, device=device)

    torch.manual_seed(seed)
    policy = PointPolicy().to(device)
    policy.point_mean[:], policy.point_std[:] = moves.mean(0), moves.std()
    for name, values, smallest in (("gripper", grippers, [STATE_SCALE[i] for i in GRIPPER]), ("action", actions, ACTION_SCALE)):
        getattr(policy, f"{name}_mean")[:] = values.mean(0)
        getattr(policy, f"{name}_std")[:] = torch.maximum(values.std(0), torch.tensor(smallest, device=device))
    goal = (actions - policy.action_mean) / policy.action_std
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-3, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2e-3, total_steps=steps)
    for _ in range(steps):
        batch = torch.randint(len(moves), (BATCH,), device=device)
        shown = torch.randint(clouds.shape[1], (BATCH, SHOWN), device=device)
        points = clouds[which[batch, None], shown] @ turns[batch].transpose(1, 2) + moves[batch, None]
        loss = nn.functional.mse_loss(policy(points, grippers[batch]), goal[batch])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    return policy.cpu().eval()
