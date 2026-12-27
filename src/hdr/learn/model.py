"""The policy network: one wrist picture in, one action out."""

import torch
from torch import nn

from hdr.data.labels import ACTION_NAMES
from hdr.sim.sensors import IMAGE_HEIGHT, IMAGE_WIDTH


class WristPolicy(nn.Module):
    """A small CNN. Each layer halves the picture, then two dense layers turn it into an action."""

    def __init__(self, action_mean=None, action_std=None):
        super().__init__()
        layers, channels = [], 3
        for width in (32, 64, 64, 128, 128):
            layers += [nn.Conv2d(channels, width, 3, stride=2, padding=1), nn.GroupNorm(8, width), nn.ReLU()]
            channels = width
        self.see = nn.Sequential(*layers, nn.Flatten())  # flattening keeps where in the picture things are
        features = self.see(torch.zeros(1, 3, IMAGE_HEIGHT, IMAGE_WIDTH)).shape[1]
        self.decide = nn.Sequential(nn.Linear(features, 256), nn.ReLU(), nn.Linear(256, len(ACTION_NAMES)))
        # The network works in units of "typical variation", so millimetres of sideways motion
        # count as much as centimetres of downward motion. Saved together with the weights.
        self.register_buffer("action_mean", torch.zeros(4) if action_mean is None else action_mean)
        self.register_buffer("action_std", torch.ones(4) if action_std is None else action_std)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Pictures as (batch, height, width, 3) bytes. Returns actions in normalised units."""
        x = images.permute(0, 3, 1, 2).float() / 127.5 - 1
        return self.decide(self.see(x))

    def act(self, images: torch.Tensor) -> torch.Tensor:
        """Actions in metres."""
        return self(images) * self.action_std + self.action_mean
