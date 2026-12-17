"""Pull fields in (dx, dy) pixel coordinates, with shape [K, H, W, 2]."""

import torch
from torch import Tensor
from torch.nn import functional as F


def pixel_grid(height: int, width: int, like: Tensor) -> Tensor:
    y, x = torch.meshgrid(
        torch.arange(height, device=like.device, dtype=like.dtype),
        torch.arange(width, device=like.device, dtype=like.dtype),
        indexing="ij",
    )
    return torch.stack((x, y), dim=-1)


def sampling_grid(flow: Tensor) -> Tensor:
    _, h, w, _ = flow.shape
    xy = pixel_grid(h, w, flow) + flow
    return 2 * xy / flow.new_tensor([w - 1, h - 1]) - 1


def pull(source: Tensor, flow: Tensor, *, padding="border", mode="bilinear") -> Tensor:
    """Sample [K, C, H, W] source at p + flow(p)."""
    return F.grid_sample(
        source, sampling_grid(flow), mode=mode, padding_mode=padding, align_corners=True
    )


def integrate(velocity: Tensor, squarings: int = 7) -> Tensor:
    """Exp(v) - Id by scaling and squaring (Eq. 4)."""
    flow = velocity / (2 ** squarings)
    for _ in range(squarings):
        sampled = pull(flow.movedim(-1, 1), flow)
        flow = flow + sampled.movedim(1, -1)
    return flow


@torch.no_grad()
def valid_masks(foreground: Tensor, forward: Tensor, reverse: Tensor) -> tuple[Tensor, Tensor]:
    def in_bounds(flow):
        return (sampling_grid(flow).abs() <= 1).all(dim=-1).unsqueeze(1)

    region = foreground.expand(len(forward), -1, -1, -1)
    on_support = pull(region.to(reverse.dtype), reverse, padding="zeros", mode="nearest") > 0.5
    return region & in_bounds(forward), on_support & in_bounds(reverse)
