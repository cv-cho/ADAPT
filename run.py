"""Run and inspect the ADAPT updates on a controlled slice stack."""

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path

import torch
from torch import Tensor

from adapt import Config, Result, restore


def phantom(seed: int, offsets: Tensor) -> tuple[Tensor, Tensor]:
    y, x = torch.meshgrid(torch.arange(128), torch.arange(128), indexing="ij")
    rng = torch.Generator().manual_seed(seed)

    def slice_at(k):
        # Shared anatomy moves smoothly; the two small disks do not correspond.
        u = x - k * (4 + 0.6 * torch.sin(y / 24))
        v = y - k * (-3 + 0.4 * torch.cos(x / 21))

        def ellipse(cx, cy, rx, ry):
            return (((u - cx) / rx).square() + ((v - cy) / ry).square() <= 1).float()

        image = 0.07 + 0.48 * ellipse(64, 64, 49, 42)
        image -= 0.27 * ellipse(44, 62, 15, 23)
        image -= 0.27 * ellipse(84, 62, 15, 23)
        image += 0.29 * ellipse(64, 89, 7, 6)
        image += 0.16 * ellipse(66, 47, 4, 5)
        if k == 0:
            image += 0.44 * ellipse(43, 53, 6, 6)
        else:
            image += 0.44 * ellipse(85, 72, 6, 6)
        noise = torch.randn(image.shape, generator=rng)
        return (image + 0.065 * noise).clamp(0, 1)

    return slice_at(0), torch.stack([slice_at(k) for k in offsets.tolist()])


def plot_support(
    target: Tensor, neighbor: Tensor, result: Result, i: int, offset: int, path: Path,
):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11.5, 8.0), layout="constrained")
    grid = fig.add_gridspec(3, 4, height_ratios=(1, 1.12, 0.65))
    panels = [
        ("Target", target, "gray", 0, 1),
        (f"Support {offset:+d}", neighbor, "gray", 0, 1),
        ("Aligned support", result.aligned[i], "gray", 0, 1),
        ("Restored target", result.image, "gray", 0, 1),
        ("Horizontal pull (px)", result.forward[i, ..., 0], "RdBu_r", -6, 6),
        ("Vertical pull (px)", result.forward[i, ..., 1], "RdBu_r", -6, 6),
        ("Signed innovation", result.innovation[i], "RdBu_r", -0.4, 0.4),
        ("Denoising weight", result.weight[i], "viridis", 0, 1),
    ]
    for j, (title, data, cmap, lo, hi) in enumerate(panels):
        ax = fig.add_subplot(grid[j // 4, j % 4])
        im = ax.imshow(data.numpy(), cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
        ax.set_title(title)
        ax.set_axis_off()
        if j >= 4:
            fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.07, pad=0.04)

    ax = fig.add_subplot(grid[2, :])
    curves = (
        ("registration", "Registration"),
        ("restoration", "Restoration"),
        ("score", "Rolling mean of combined loss"),
    )
    for name, label in curves:
        ax.plot([getattr(row, name) for row in result.trace], label=label)
    ax.axvline(result.selected, color="black", linestyle=":", label="Selected state")
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.27))
    ax.set(xlabel="Completed update pairs", ylabel="Loss")
    fig.savefig(path, dpi=145)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slices", type=int, choices=(2, 3), default=3)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--fixed", action="store_true", help="Use the last update, without plateau stopping.")
    parser.add_argument("--no-correction", action="store_true")
    parser.add_argument("--no-weighting", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    torch.set_num_threads(1)
    config = Config(
        steps=args.steps, seed=args.seed, adaptive=not args.fixed,
        correction=not args.no_correction, weighting=not args.no_weighting,
    )
    offsets = torch.tensor([1] if args.slices == 2 else [-1, 1])
    target, supports = phantom(config.seed, offsets)
    result = restore(target, supports, offsets, config=config)
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "config": asdict(config), "offsets": offsets.tolist(),
        "selected": result.selected, "completed": result.trace[-1].updates,
    }
    with (args.output / "run.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    with (args.output / "trace.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=asdict(result.trace[0]).keys())
        writer.writeheader()
        writer.writerows(asdict(row) for row in result.trace)
    for i, offset in enumerate(offsets.tolist()):
        path = args.output / f"support_{offset:+d}.png"
        plot_support(target, supports[i], result, i, offset, path)
    print(f"Selected update {result.selected} of {result.trace[-1].updates}. Results: {args.output}")


if __name__ == "__main__":
    main()
