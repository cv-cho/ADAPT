"""Pairwise ADAPT losses. Intensities are in normalized units (scale = 1)."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .geometry import integrate, pull, valid_masks


@dataclass
class Alignment:
    forward: Tensor
    reverse: Tensor
    aligned: Tensor
    delta: Tensor
    weight: Tensor
    valid: Tensor
    threshold: Tensor
    loss: Tensor


def weighted_mse(error: Tensor, weight: Tensor) -> Tensor:
    """Normalize within each pair before averaging across supports."""
    mass = weight.flatten(1).sum(1)
    if (mass <= 0).any():
        raise ValueError("Each support needs at least one valid pixel.")
    cost = (error.square() * weight).flatten(1).sum(1)
    return (cost / mass).mean()


@torch.no_grad()
def innovation(residual: Tensor, valid: Tensor, gamma: float) -> tuple[Tensor, Tensor, Tensor]:
    """One pooled MAD threshold, separate signed corrections and weights (Eq. 5)."""
    values = residual[valid]
    if values.numel() == 0:
        raise ValueError("No valid pixels for the residual scale.")
    mad = (values - values.median()).abs().median()
    threshold = 3 * mad / 0.67448975
    delta = residual.sign() * (residual.abs() - threshold).relu()
    weight = torch.exp(-delta.abs() / gamma).clamp_min(1e-6)
    return delta, weight * valid, threshold


def smoothness(velocity: Tensor) -> Tensor:
    dx = velocity.diff(dim=2).square().mean()
    dy = velocity.diff(dim=1).square().mean()
    return 0.5 * (dx + dy)


def registration(
    estimates: Tensor, supports: Tensor, velocity: Tensor, foreground: Tensor, *,
    gamma: float, correction: bool, weighting: bool,
) -> Alignment:
    """Bidirectional fit to frozen estimates (Eq. 6)."""
    forward = integrate(velocity)
    reverse = integrate(-velocity)
    valid_t, valid_s = valid_masks(foreground, forward, reverse)
    target = estimates[:1].detach().expand_as(supports)
    neighbors = estimates[1:].detach()
    residual = pull(neighbors, forward) - target
    delta, weight, threshold = innovation(residual, valid_t, gamma)

    # The reverse residual lives on the support grid, not on the target grid.
    signed = delta if correction else torch.zeros_like(delta)
    transported = pull(signed, reverse, padding="zeros")
    backward_error = pull(target, reverse) + transported - neighbors
    fidelity = 0.5 * (
        weighted_mse(residual - signed, valid_t) + weighted_mse(backward_error, valid_s)
    )
    loss = fidelity + 0.01 * smoothness(velocity)
    aligned = pull(supports.detach(), forward.detach())
    return Alignment(
        forward, reverse, aligned, delta, weight if weighting else valid_t.float(),
        valid_t, threshold, loss,
    )


def restoration(denoiser: nn.Module, target: Tensor, aligned: Tensor, weight: Tensor) -> tuple[Tensor, Tensor]:
    """Forward prediction, reverse prediction and consistency (Eq. 7)."""
    aligned, weight = aligned.detach(), weight.detach()
    prediction = denoiser(torch.cat((target, aligned)))
    x_t, x_s = prediction[:1], prediction[1:]
    forward = weighted_mse(x_t - aligned, weight)
    backward = weighted_mse(x_s - target, weight)
    consistency = weighted_mse(x_t - x_s, weight)
    return x_t, forward + 0.1 * backward + 0.1 * consistency
