"""Compact networks for the single-resolution solver."""

import torch
from torch import Tensor, nn

from .geometry import pixel_grid


class Denoiser(nn.Module):
    """Shared residual predictor for target and aligned supports (Eq. 3)."""

    def __init__(self):
        super().__init__()
        self.residual = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1, padding_mode="reflect"),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1, padding_mode="reflect"),
            nn.SiLU(),
            nn.Conv2d(16, 1, 3, padding=1, padding_mode="reflect"),
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, z: Tensor) -> Tensor:
        return z - self.residual(z)


class VelocityField(nn.Module):
    """Map normalized position and signed slice offset to stationary velocity."""

    def __init__(self):
        super().__init__()
        self.field = nn.Sequential(
            nn.Linear(3, 24), nn.Tanh(),
            nn.Linear(24, 24), nn.Tanh(),
            nn.Linear(24, 2),
        )
        nn.init.zeros_(self.field[-1].weight)
        nn.init.zeros_(self.field[-1].bias)

    def forward(self, offsets: Tensor, height: int, width: int) -> Tensor:
        xy = pixel_grid(height, width, offsets)
        xy = 2 * xy / xy.new_tensor([width - 1, height - 1]) - 1
        k = offsets / offsets.abs().max()
        coords = torch.cat((
            xy.expand(len(k), -1, -1, -1),
            k[:, None, None, None].expand(-1, height, width, 1),
        ), dim=-1)
        return self.field(coords)
