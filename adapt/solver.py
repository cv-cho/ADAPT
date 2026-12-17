"""Single-resolution, cold-start version of Algorithm 1."""

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
import math

import torch
from torch import Tensor

from .models import Denoiser, VelocityField
from .objective import Alignment, registration, restoration


@dataclass(frozen=True)
class Config:
    steps: int = 150
    seed: int = 7
    gamma: float = 0.045
    correction: bool = True
    weighting: bool = True
    adaptive: bool = True
    window: int = 12
    patience: int = 25

    def __post_init__(self):
        if min(self.steps, self.window, self.patience) < 1:
            raise ValueError("steps, window and patience must be positive.")
        if self.gamma <= 0 or not math.isfinite(self.gamma):
            raise ValueError("gamma must be finite and positive.")


@dataclass(frozen=True)
class Record:
    updates: int
    registration: float
    restoration: float
    score: float | None
    threshold: float
    mean_weight: float
    valid_fraction: float


@dataclass
class Result:
    image: Tensor
    aligned: Tensor
    forward: Tensor
    reverse: Tensor
    innovation: Tensor
    weight: Tensor
    selected: int
    trace: list[Record]


def _snapshot(image: Tensor, state: Alignment, step: int, trace: list[Record]) -> Result:
    return Result(
        image=image[0, 0].detach().clone(),
        aligned=state.aligned[:, 0].detach().clone(),
        forward=state.forward.detach().clone(),
        reverse=state.reverse.detach().clone(),
        innovation=state.delta[:, 0].detach().clone(),
        weight=state.weight[:, 0].detach().clone(),
        selected=step,
        trace=trace,
    )


def _inputs(target: Tensor, supports: Tensor, offsets: Tensor, foreground: Tensor | None):
    if target.ndim != 2 or min(target.shape) < 4:
        raise ValueError("Expected a 2D target of at least 4 x 4 pixels.")
    if supports.ndim != 3 or supports.shape[1:] != target.shape or len(supports) == 0:
        raise ValueError("Expected noisy supports [K,H,W] on the target lattice.")
    k = torch.as_tensor(offsets, device="cpu", dtype=torch.float32).detach()
    if k.shape != (len(supports),) or not k.isfinite().all() or (k == 0).any():
        raise ValueError("Supply one finite nonzero offset per support.")
    if k.unique().numel() != k.numel():
        raise ValueError("Support offsets must be distinct.")
    if foreground is None:
        foreground = torch.ones_like(target, dtype=torch.bool)
    if foreground.shape != target.shape or foreground.dtype != torch.bool or not foreground.any():
        raise ValueError("Expected a nonempty boolean foreground on the target grid.")
    z = torch.cat((target[None], supports)).detach().to(device="cpu", dtype=torch.float32)
    if not z.isfinite().all() or z.min() < 0 or z.max() > 1:
        raise ValueError("Expected finite intensities in [0,1].")
    return z[:, None], k, foreground.cpu()[None, None]


def restore(
    target: Tensor, supports: Tensor, offsets: Tensor, *,
    config: Config = Config(), foreground: Tensor | None = None,
) -> Result:
    """Fit one noisy target [H,W] and K noisy supports [K,H,W] from scratch."""
    z, k, region = _inputs(target, supports, offsets, foreground)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config.seed)
        model, field = Denoiser(), VelocityField()
    teacher = deepcopy(model).requires_grad_(False)
    reg_opt = torch.optim.Adam(field.parameters(), lr=0.018)
    den_opt = torch.optim.Adam(model.parameters(), lr=0.002)
    window = deque(maxlen=config.window)
    trace = []
    best, stale, selected = math.inf, 0, None

    warmup = 20
    for step in range(config.steps + 1):
        with torch.no_grad():
            estimates = torch.lerp(z, teacher(z), min(1.0, step / warmup))
        velocity = field(k, *target.shape)
        state = registration(
            estimates, z[1:], velocity, region, gamma=config.gamma,
            correction=config.correction, weighting=config.weighting,
        )
        image, den_loss = restoration(model, z[:1], state.aligned, state.weight)
        reg, den = state.loss.item(), den_loss.item()
        if not math.isfinite(reg + den):
            raise FloatingPointError(f"Non-finite objective at update {step}")
        window.append(reg + den)
        score = sum(window) / config.window if len(window) == config.window else None
        trace.append(Record(
            step, reg, den, score, state.threshold.item(),
            state.weight[state.valid].mean().item(), state.valid.float().mean().item(),
        ))

        # The score and saved maps refer to the same pre-update state.
        if config.adaptive and score is not None and step >= warmup:
            if score < best - 1e-6:
                best, stale = score, 0
                selected = _snapshot(image, state, step, trace)
            else:
                stale += 1
        if step == config.steps or stale >= config.patience:
            break

        reg_opt.zero_grad()
        state.loss.backward()
        reg_opt.step()
        den_opt.zero_grad()
        den_loss.backward()
        den_opt.step()
        with torch.no_grad():
            for avg, current in zip(teacher.parameters(), model.parameters()):
                avg.lerp_(current, 0.1)

    if selected is None:
        selected = _snapshot(image, state, step, trace)
    return selected
