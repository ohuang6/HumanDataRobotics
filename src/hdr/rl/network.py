"""What the robot thinks with: an actor that picks actions, and critics that score them.

    128 points -> PointNet -> 256 numbers, + up, height, opening, held = the state (262)

    actor     state           -> a mean and a spread for each of the 7 action numbers
    critic    state + action  -> Q: the reward still to come after doing this action here

Inside, every action number is between -1 and 1. `to_robot` turns them into what PickupEnv.step wants.
Every input and output has a row per step: points (rows, 128, 3), gripper (rows, 6), actions (rows, 7).
"""

import math

import torch
from torch import nn
from torch.nn.functional import softplus

from hdr.rl.env import GRIPPER

ACTIONS = 7  # move (3), turn (3), grip
MOVE, TURN = 0.05, 0.25  # metres and radians: the most it can ask for in one step, along or about each axis
SUMMARY = 256  # numbers the PointNet turns the points into
STATE = SUMMARY + len(GRIPPER)
HIDDEN = 256
LENGTH = 0.1  # metres; lengths go in as multiples of this, because networks like numbers around 1


def mlp(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(inputs, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, outputs)
    )


class Critic(nn.Module):
    """Two critics that share a PointNet. The PointNet lives here because only the critics train it."""

    def __init__(self):
        super().__init__()
        self.each_point = nn.Sequential(
            nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, SUMMARY)
        )
        self.a, self.b = mlp(STATE + ACTIONS, 1), mlp(STATE + ACTIONS, 1)
        self.register_buffer("gripper_scale", torch.tensor([1.0, 1, 1, LENGTH, LENGTH, 1]))

    def see(self, points: torch.Tensor, gripper: torch.Tensor) -> torch.Tensor:
        """The state (rows, 262), from what the robot sees."""
        return torch.cat([self.each_point(points / LENGTH).amax(dim=1), gripper / self.gripper_scale], dim=1)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Each critic's score (rows,) for doing `action` in `state`."""
        both = torch.cat([state, action], dim=1)
        return self.a(both)[:, 0], self.b(both)[:, 0]


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = mlp(STATE, 2 * ACTIONS)

    def forward(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """An action picked at random from the Gaussians, and the logarithm of how likely it was."""
        mean, log_spread = self.layers(state).chunk(2, dim=1)
        spread = log_spread.clamp(-5, 2).exp()  # neither so small nor so large that the numbers blow up
        picked = mean + spread * torch.randn_like(mean)
        log_prob = -((picked - mean) / spread) ** 2 / 2 - spread.log() - math.log(2 * math.pi) / 2
        # Squashing with tanh packs the actions closer together near the limits, which makes them more likely there
        log_prob = log_prob - 2 * (math.log(2) - picked - softplus(-2 * picked))
        return torch.tanh(picked), log_prob.sum(dim=1)

    def typical(self, state: torch.Tensor) -> torch.Tensor:
        """The action without any randomness, for when it is done learning."""
        return torch.tanh(self.layers(state)[:, :ACTIONS])


def to_robot(action):
    """From numbers between -1 and 1 to metres, radians and a grip between 0 and 1."""
    return [*(action[:3] * MOVE), *(action[3:6] * TURN), (action[6] + 1) / 2]
