# Inside one ADAPT update

[Solver](../adapt/solver.py) | [Objectives](../adapt/objective.py) | [Geometry](../adapt/geometry.py)

## Inputs and outputs

For a single fit, `restore` takes one noisy target of shape [H, W], noisy supports [K, H, W] and K distinct signed offsets. Intensities lie in [0, 1]. An optional boolean foreground selects the region to fit on the target grid. In the default run, all geometrically valid pixels participate.

```python
import torch
from adapt import Config, restore
from run import phantom

torch.set_num_threads(1)
offsets = torch.tensor([-1, 1])
target, supports = phantom(seed=7, offsets=offsets)
fit = restore(target, supports, offsets, config=Config(steps=150))
print(fit.trace[fit.selected])
```

The result contains the restored target [H, W], per-support aligned observations, innovations and weights [K, H, W], and two pull fields [K, H, W, 2]. All maps correspond to the selected state. The trace continues through the last evaluated state.

## From velocity to displacement

The field network takes normalized position and signed offset as input. Each output vector stores horizontal then vertical motion in pixels. A pull at $(x,y)$ reads the source at $(x+u_x,y+u_y)$. The forward field samples the support onto the target grid; the reverse field samples the target onto the support grid.

Integrating $v$ and $-v$ separately matters for spatially varying motion. In general, negating the final forward displacement does not give the reverse displacement.

## Two uses of the same mismatch

Let $q_t$ and $q_k$ be the current target and support estimates from the moving-average denoiser. For each support:

$$
r_k = W(q_k,u_k^+) - q_t, \qquad
\Delta_k = \mathrm{sign}(r_k)\max(|r_k|-\tau,0).
$$

The solver pools valid residuals across all supports to compute $\tau$ as three times the Gaussian-consistent median absolute deviation. It then treats $\Delta_k$ as fixed during differentiation.

**Registration.** The forward error is $r_k-\Delta_k$. In the reverse direction the correction must move to the support grid:

$$
e_k^- = W(q_t,u_k^-) + W_0(\Delta_k,u_k^-) - q_k .
$$

The second warp uses zero padding. Gradients flow through its sampling coordinates, but not into the estimated correction. Both directions use binary validity masks. A finite-difference penalty discourages abrupt velocity changes.

**Restoration.** The weight on the target grid is

$$
M_k = H_k^+\max(10^{-6},\exp(-|\Delta_k|/\gamma)).
$$

Here $H_k^+$ restricts the loss to valid foreground. The weight applies to target-to-neighbor prediction, neighbor-to-target prediction and agreement between the two outputs. Each term is normalized by the sum of weights for that pair before averaging across supports. The aligned noisy support and the weights are detached; the denoiser never predicts a target corrected with $\Delta_k$.

Disabling correction changes the registration residuals in both directions. Disabling weighting replaces $M_k$ by $H_k^+$. The innovation map is still computed for inspection when either or both paths are disabled.

## Reading the trace

Row zero precedes the first optimizer step. Row $j$ records the state after $j$ pairs of updates. Both losses use the same alignment; registration and denoising have separate Adam optimizers and gradient graphs.

The CPU configuration blends the observations into EMA estimates over 20 updates. The score is the rolling mean of the sum of the two losses. With the defaults, the window covers 12 states and the first eligible state is update 20. An improvement greater than $10^{-6}$ saves the current output and maps. After 25 consecutive eligible states without improvement, optimization stops.

If the budget ends before selection is eligible, the last state is returned. Fixed-budget runs always return the last state. The stopping score measures the optimization trajectory, not reference-image quality.
