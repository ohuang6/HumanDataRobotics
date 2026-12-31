"""How the robot learns from what it tried: soft actor-critic (SAC), with a replay buffer.

One `update` draws random steps from the buffer, and then
    1. critics: move each score towards  reward + 0.95 x (score of what the actor would do next)
    2. actor:   make actions that the critics score highly more likely, while staying varied
    3. bonus:   raise the reward for being varied if the actor is too predictable, lower it if it is too random
    4. targets: move the slow copies of the critics a little towards the real ones
"""

import copy

import numpy as np
import torch

from hdr.learn.points import SHOWN
from hdr.rl.env import GRIPPER
from hdr.rl.network import ACTIONS, Actor, Critic

BUFFER = 500_000  # steps remembered; then the newest replaces the oldest
BATCH = 256  # steps drawn for each update
DISCOUNT = 0.95  # how much a reward one step later counts. With 0.99 the critics' mistakes piled up, and it unlearned
FOLLOW = 0.005  # how far the target critics move towards the online ones after each update
VARIETY = -float(ACTIONS)  # how random the actor should stay
FIRST_BONUS = 0.01  # the bonus for being random at the start; small next to the 6 points of a pickup
LEARNING_RATE = 3e-4


class ReplayBuffer:
    """Everything the robots did: state, action, reward, next state, and if it ended in success."""

    def __init__(self, size: int = BUFFER, seed: int = 0):
        self.size, self.count = size, 0
        self.rng = np.random.default_rng(seed)
        shapes = ((SHOWN, 3), (len(GRIPPER),), (ACTIONS,), (), (SHOWN, 3), (len(GRIPPER),), ())
        self.columns = [np.zeros((size, *shape), np.float32) for shape in shapes]

    def add(self, seen, action, reward, seen_next, success) -> None:
        for column, value in zip(self.columns, (*seen, action, reward, *seen_next, success)):
            column[self.count % self.size] = value
        self.count += 1

    def draw(self, rows: int, device: str) -> list[torch.Tensor]:
        picked = self.rng.integers(min(self.count, self.size), size=rows)
        return [torch.from_numpy(column[picked]).to(device) for column in self.columns]


class Learner:
    def __init__(self, device: str):
        self.device = device
        self.critic, self.actor = Critic().to(device), Actor().to(device)
        self.target = copy.deepcopy(self.critic).requires_grad_(False)
        self.log_bonus = torch.tensor(np.log(FIRST_BONUS), dtype=torch.float32, device=device, requires_grad=True)
        self.train_critic = torch.optim.Adam(self.critic.parameters(), LEARNING_RATE)
        self.train_actor = torch.optim.Adam(self.actor.parameters(), LEARNING_RATE)
        self.train_bonus = torch.optim.Adam([self.log_bonus], LEARNING_RATE)

    @torch.no_grad()
    def act(self, points: np.ndarray, gripper: np.ndarray, explore: bool = True) -> np.ndarray:
        """An action (rows, 7) for each robot. Random around the typical one while exploring."""
        points, gripper = (torch.as_tensor(x, dtype=torch.float32, device=self.device) for x in (points, gripper))
        state = self.critic.see(points, gripper)
        return (self.actor(state)[0] if explore else self.actor.typical(state)).cpu().numpy()

    def update(self, buffer: ReplayBuffer) -> torch.Tensor:
        """Learn a little from random steps in the buffer. Returns the critics' average score for them."""
        points, gripper, action, reward, next_points, next_gripper, success = buffer.draw(BATCH, self.device)
        bonus = self.log_bonus.exp().detach()

        # 1. Critics. After a success there is no future. When time ran out there was, so that still counts
        with torch.no_grad():
            next_action, next_log_prob = self.actor(self.critic.see(next_points, next_gripper))
            lower = torch.minimum(*self.target(self.target.see(next_points, next_gripper), next_action))
            goal = reward + DISCOUNT * (1 - success) * (lower - bonus * next_log_prob)
        state = self.critic.see(points, gripper)
        a, b = self.critic(state, action)
        _step(self.train_critic, ((a - goal) ** 2).mean() + ((b - goal) ** 2).mean())

        # 2. Actor. It uses the PointNet but does not train it
        state = state.detach()
        tried, log_prob = self.actor(state)
        _step(self.train_actor, (bonus * log_prob - torch.minimum(*self.critic(state, tried))).mean())

        # 3. Bonus
        _step(self.train_bonus, -self.log_bonus * (log_prob.detach().mean() + VARIETY))

        # 4. Targets
        with torch.no_grad():
            for slow, online in zip(self.target.parameters(), self.critic.parameters()):
                slow.lerp_(online, FOLLOW)
        return a.detach().mean()

    def save(self, path) -> None:
        torch.save({"critic": self.critic.state_dict(), "actor": self.actor.state_dict()}, path)

    def load(self, path) -> None:
        saved = torch.load(path, map_location=self.device)
        self.critic.load_state_dict(saved["critic"])
        self.actor.load_state_dict(saved["actor"])


def _step(optimizer: torch.optim.Optimizer, loss: torch.Tensor) -> None:
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
