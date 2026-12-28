"""The state → action version of the problem.

A state says where things are, whoever or whatever is doing the grasping. It means the same for a
person's hand (once converted to a gripper) and for the robot, however each was measured:

    object position   where the object is, seen from the gripper (3 numbers, metres)
    object axis       which way the object points, seen from the gripper (3; zeros for a ball)
    up                which way is up, seen from the gripper (3). This is its tilt
    height            of the gripper above the table (metres)
    opening           between the jaws (metres)
    held              1 if the object is being held, otherwise 0. The robot feels this as grip
                      force. In a video, it is from when the object leaves the table

For objects of different shapes, six more numbers describe the box around the object:

    short side        which way the box's shortest side points, seen from the gripper (3)
    sizes             the box's side lengths, longest first (3, metres). The object axis above is
                      the longest side

An action is the change in the gripper's own state over the next moment:

    move              along the gripper's axes (3, metres)
    turn              axis times angle, along the gripper's axes (3, radians)
    opening           at the end of the move (metres). While the object is held this is SQUEEZE less
                      than the demo's: a video shows how wide a hand is, but not that it presses

The gripper's own x, y and heading are left out on purpose. They let the policy tie a pickup to a
place: with them, policies trained on three human clips picked up a can 24 times in 96, without
them 43.
"""

from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import nn

from hdr.kinematics.transforms import make_transform, rotation_to_vector, vector_to_rotation

STATE_SIZE, BOX_STATE_SIZE, ACTION_SIZE = 12, 18, 7
SQUEEZE = 0.01  # metres to close beyond the demo's width while holding, so the jaws press
# The smallest change in each number that is worth noticing. If something never changes in the
# demos, such as the tilt, scaling by its spread would turn a tiny wobble into a huge signal.
STATE_SCALE = [0.01] * 3 + [0.1] * 6 + [0.01, 0.005, 0.3] + [0.1] * 3 + [0.01] * 3
ACTION_SCALE = [0.005] * 3 + [0.05] * 3 + [0.005]

# How far off the path the shifted copies are: 5 mm at the object, plus 10% of the distance to it
NUDGE_NEAR, NUDGE_FAR = 0.005, 0.1
NUDGE_TURN, NUDGE_OPENING = 0.03, 0.002  # radians, metres
NUDGE_SIZE = 0.005  # metres; sizes measured in videos are not exact, so do not rely on them too much


@dataclass(frozen=True)
class Motion:
    """One demo, from a script or a person: a row per moment, in the robot's base frame."""

    grippers: np.ndarray  # (rows, 4, 4)
    openings: np.ndarray  # (rows,) metres between the jaws
    object_positions: np.ndarray  # (rows, 3)
    object_axes: np.ndarray | None = None  # (rows, 3), or None for something round like a ball
    held: np.ndarray | None = None  # (rows,) True while the object is held; None if it never is
    short_sides: np.ndarray | None = None  # (rows, 3) where the box's shortest side points; None without a box
    sizes: np.ndarray | None = None  # (3,) or (rows, 3) the box's side lengths, longest first
    grips: np.ndarray | None = None  # (rows,) True while the person's fingers grip the object; only points.py uses it

    @property
    def is_held(self) -> np.ndarray:
        return np.zeros(len(self.grippers), dtype=bool) if self.held is None else self.held


def _seen_from(rotation: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """Directions (rows, 3) seen from the gripper. A box is the same upside down, so of the two ways
    each could point, always use the one whose biggest number is positive."""
    axes = np.einsum("nji,nj->ni", rotation, axes)
    biggest = np.take_along_axis(axes, np.abs(axes).argmax(axis=1)[:, None], axis=1)
    return axes * np.where(biggest < 0, -1, 1)


def make_states(motion: Motion) -> np.ndarray:
    """(rows, 12), or (rows, 18) if the object has a box, in the order listed at the top of this file. The table is z = 0."""
    rotation, position = motion.grippers[:, :3, :3], motion.grippers[:, :3, 3]
    where = np.einsum("nji,nj->ni", rotation, motion.object_positions - position)
    axis = np.zeros_like(where) if motion.object_axes is None else _seen_from(rotation, motion.object_axes)
    states = [where, axis, rotation[:, 2], position[:, 2], motion.openings, motion.is_held]
    if motion.sizes is not None:
        states += [_seen_from(rotation, motion.short_sides), np.broadcast_to(motion.sizes, where.shape)]
    return np.column_stack(states)


def state_now(gripper: np.ndarray, opening: float, held: bool, object_position, object_axis=None, short_side=None, sizes=None) -> np.ndarray:
    """(12,) or, with a box, (18,) The state at one moment, for a robot that is running."""
    axes, short_sides = (None if side is None else np.asarray(side)[None] for side in (object_axis, short_side))
    position = np.asarray(object_position)[None]
    return make_states(Motion(gripper[None], np.array([opening]), position, axes, np.array([held]), short_sides, sizes))[0]


def make_actions(motion: Motion, ahead: int, start: np.ndarray | None = None) -> np.ndarray:
    """(rows, 7). What takes the gripper to where the demo has it `ahead` rows later.

    Before the object is held, no action looks past the moment it is: finish the grasp, then lift.
    The end of the demo is held still. `start` replaces the poses the moves begin from.
    """
    start = motion.grippers if start is None else start
    later, held = np.minimum(np.arange(len(start)) + ahead, len(start) - 1), motion.is_held
    if held.any():
        later = np.where(held, later, np.minimum(later, held.argmax()))
    goal = motion.grippers[later]
    move = np.einsum("nji,nj->ni", start[:, :3, :3], goal[:, :3, 3] - start[:, :3, 3])
    turn = [rotation_to_vector(a.T @ b) for a, b in zip(start[:, :3, :3], goal[:, :3, :3], strict=True)]
    openings = np.clip(motion.openings[later] - SQUEEZE * held[later], 0, None)
    return np.column_stack([move, turn, openings])


def nudge(motion: Motion, rng: np.random.Generator) -> Motion:
    """The demo again, as if the gripper were slightly off its path, heading back to the same goal.

    A demo only shows one perfect path, so without this the policy has no idea what to do a few
    millimetres to the side of it. The goals are still the demonstrator's own.
    """
    rows = len(motion.grippers)
    distance = np.linalg.norm(motion.object_positions - motion.grippers[:, :3, 3], axis=1)
    offset = rng.normal(size=(rows, 3)) * (NUDGE_NEAR + NUDGE_FAR * distance)[:, None]
    grippers = motion.grippers.copy()
    grippers[:, :3, 3] += offset
    tilts = rng.normal(scale=NUDGE_TURN, size=(rows, 3))
    grippers[:, :3, :3] = np.array([r @ vector_to_rotation(t) for r, t in zip(grippers[:, :3, :3], tilts, strict=True)])
    objects = motion.object_positions + offset * motion.is_held[:, None]  # a held object moves along
    openings = np.clip(motion.openings + rng.normal(scale=NUDGE_OPENING, size=rows), 0, None)
    moved = replace(motion, grippers=grippers, openings=openings, object_positions=objects)
    if motion.sizes is not None:
        moved = replace(moved, sizes=np.clip(motion.sizes + rng.normal(scale=NUDGE_SIZE, size=(rows, 3)), 0.005, None))
    return moved


def nudged(motion: Motion, ahead: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """States and actions of a nudged copy."""
    moved = nudge(motion, rng)
    return make_states(moved), make_actions(motion, ahead, start=moved.grippers)


def apply_action(last_target: np.ndarray, action: np.ndarray) -> tuple[np.ndarray, float]:
    """The next gripper pose to command and each finger's command. Undoes `make_actions`."""
    step = make_transform(vector_to_rotation(action[3:6]), action[:3])
    return last_target @ step, float(action[6]) / 2


class StatePolicy(nn.Module):
    """A small network: 12 or 18 numbers in, 7 numbers out. Scaling is saved with the weights."""

    def __init__(self, states=None, actions=None, size: int = STATE_SIZE):
        super().__init__()
        size = size if states is None else states.shape[1]
        self.layers = nn.Sequential(
            nn.Linear(size, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, ACTION_SIZE)
        )
        for name, values, smallest in (("state", states, STATE_SCALE[:size]), ("action", actions, ACTION_SCALE)):
            smallest = torch.tensor(smallest)
            mean = torch.zeros(len(smallest)) if values is None else values.mean(0)
            std = smallest if values is None else torch.maximum(values.std(0), smallest)
            self.register_buffer(f"{name}_mean", mean)
            self.register_buffer(f"{name}_std", std)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """Actions in units of their typical variation."""
        return self.layers((states - self.state_mean) / self.state_std)

    def act(self, states: torch.Tensor) -> torch.Tensor:
        return self(states) * self.action_std + self.action_mean


def train(motions: list[Motion], ahead: int, nudges: int = 4, steps: int = 2500, seed: int = 0) -> StatePolicy:
    """Learn from the demos as they are, plus `nudges` slightly shifted copies of each."""
    rng = np.random.default_rng(seed)
    pairs = [(make_states(m), make_actions(m, ahead)) for m in motions]
    pairs += [nudged(m, ahead, rng) for m in motions for _ in range(nudges)]
    states, actions = (torch.as_tensor(np.concatenate(x), dtype=torch.float32) for x in zip(*pairs, strict=True))

    torch.manual_seed(seed)
    policy = StatePolicy(states, actions)
    goal = (actions - policy.action_mean) / policy.action_std
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-3, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2e-3, total_steps=steps)
    for _ in range(steps):
        rows = torch.randint(len(states), (min(512, len(states)),))
        loss = nn.functional.mse_loss(policy(states[rows]), goal[rows])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    return policy.eval()
