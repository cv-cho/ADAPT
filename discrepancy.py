"""A two-slice example of discrepancy-aware alignment and filtering."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass
class Result:
    shift_xy: Tensor
    aligned: Tensor
    innovation: Tensor
    reliability: Tensor
    filtered: Tensor


class CenteredFilter(nn.Module):
    def __init__(self):
        super().__init__()
        axis = torch.arange(-2, 3, dtype=torch.float32)
        self.logits = nn.Parameter(-(axis[:, None].square() + axis.square()))

    def forward(self, image: Tensor) -> Tensor:
        # Symmetry keeps the filter from learning a translation.
        kernel = self.logits.flatten().softmax(0).view(5, 5)
        kernel = (kernel + kernel.flip((0, 1))) / 2
        padded = F.pad(image, (2, 2, 2, 2), mode="reflect")
        return F.conv2d(padded, kernel[None, None])


def align(image: Tensor, shift_xy: Tensor) -> Tensor:
    """At (x, y) read the neighbor at (x + dx, y + dy), in pixels."""
    height, width = image.shape[-2:]
    translation = 2 * shift_xy / image.new_tensor([width, height])
    identity = torch.eye(2, device=image.device, dtype=image.dtype)
    affine = torch.column_stack((identity, translation))
    grid = F.affine_grid(affine[None], image.shape, align_corners=False)
    return F.grid_sample(image, grid, align_corners=False, padding_mode="border")


@torch.no_grad()
def innovation(residual: Tensor) -> Tensor:
    """Keep the signed excess beyond the example's noise tolerance."""
    return residual.sign() * (residual.abs() - 0.09).relu()


def reliability(delta: Tensor) -> Tensor:
    return torch.exp(-delta.abs() / 0.06)


def interior(image: Tensor) -> Tensor:
    # The shift is bounded by 6 pixels and the filter radius is 2.
    return image[..., 8:-8, 8:-8]


def fit_pair(target: Tensor, neighbor: Tensor, steps: int = 90) -> Result:
    """Fit a translation and a centered filter to two noisy 2D arrays on CPU."""
    if target.ndim != 2 or target.shape != neighbor.shape or min(target.shape) <= 16:
        raise ValueError("Expected matching 2D arrays larger than 16 pixels per side.")
    if steps < 1:
        raise ValueError("steps must be positive")
    pair = torch.stack((target, neighbor)).detach().to(device="cpu", dtype=torch.float32)
    if not torch.isfinite(pair).all():
        raise ValueError("Inputs must be finite.")
    pair = pair[:, None]
    model = CenteredFilter()
    shift = nn.Parameter(torch.zeros(2))
    registration = torch.optim.Adam([shift], lr=0.18)
    filtering = torch.optim.Adam(model.parameters(), lr=0.055)

    for _ in range(steps):
        target_est, neighbor_est = model(pair).chunk(2)
        residual = align(neighbor_est.detach(), shift) - target_est.detach()
        delta = innovation(residual)

        # Registration sees the signed correction, not the reliability weights.
        registration.zero_grad()
        interior(residual - delta).square().mean().backward()
        registration.step()
        with torch.no_grad():
            shift.clamp_(-6, 6)

        # Refresh the weights at the new alignment. Predict the noisy neighbor.
        with torch.no_grad():
            aligned = align(pair[1:], shift)
            delta = innovation(align(neighbor_est, shift) - target_est)
            weight = interior(reliability(delta))
        filtering.zero_grad()
        error = interior(target_est - aligned)
        loss = (weight * error.square()).sum() / weight.sum()
        loss.backward()
        filtering.step()

    with torch.no_grad():
        target_est, neighbor_est = model(pair).chunk(2)
        aligned = align(pair[1:], shift)
        delta = innovation(align(neighbor_est, shift) - target_est)[0, 0]
        return Result(
            shift_xy=shift.detach(),
            aligned=aligned[0, 0],
            innovation=delta,
            reliability=reliability(delta),
            filtered=target_est[0, 0],
        )
