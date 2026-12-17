"""Generate a noisy pair and visualize the fitted quantities."""

from pathlib import Path

import torch
from torch import Tensor

from discrepancy import Result, fit_pair, interior


def synthetic_pair(seed: int = 7) -> tuple[Tensor, Tensor]:
    y, x = torch.meshgrid(torch.arange(128), torch.arange(128), indexing="ij")
    rng = torch.Generator().manual_seed(seed)

    def scene(x: Tensor, y: Tensor, target: bool) -> Tensor:
        def ellipse(cx, cy, rx, ry):
            return (((x - cx) / rx).square() + ((y - cy) / ry).square() <= 1).float()

        image = 0.07 + 0.48 * ellipse(64, 64, 49, 42)
        image -= 0.27 * ellipse(44, 62, 15, 23)
        image -= 0.27 * ellipse(84, 62, 15, 23)
        image += 0.29 * ellipse(64, 89, 7, 6)
        image += 0.16 * ellipse(66, 47, 4, 5)
        if target:
            image += 0.44 * ellipse(43, 53, 6, 6)
        else:
            image += 0.44 * ellipse(85, 72, 6, 6)
        noise = torch.randn(image.shape, generator=rng)
        return (image + 0.065 * noise).clamp(0, 1)

    # Common shapes appear four pixels right and three pixels up in the neighbor.
    return scene(x, y, True), scene(x - 4, y + 3, False)


def plot_pair(target: Tensor, neighbor: Tensor, result: Result, path: Path) -> None:
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10.8, 8.2), facecolor="white")
    fig.suptitle("ADAPT: synthetic slice pair", fontsize=17, fontweight="bold", y=0.98)
    panels = [
        ("Noisy target", target, "gray", 0, 1),
        ("Noisy neighbor", neighbor, "gray", 0, 1),
        ("Aligned neighbor", result.aligned, "gray", 0, 1),
        ("Signed innovation", result.innovation, "RdBu_r", -0.4, 0.4),
        ("Reliability", result.reliability, "viridis", 0, 1),
        ("Filtered target", result.filtered, "gray", 0, 1),
    ]
    for i, (title, data, cmap, lo, hi) in enumerate(panels):
        row, col = divmod(i, 3)
        left = 0.035 + 0.32 * col
        bottom = 0.535 - 0.435 * row
        ax = fig.add_axes([left, bottom, 0.29, 0.382])
        im = ax.imshow(
            interior(data).numpy(), cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest"
        )
        ax.set_title(title, fontsize=13, pad=7)
        ax.set_axis_off()
        if row == 1:
            legend = fig.add_axes([left + 0.025, 0.063, 0.24, 0.014])
            bar = fig.colorbar(im, cax=legend, orientation="horizontal")
            bar.set_ticks([lo, (lo + hi) / 2, hi])
            bar.outline.set_visible(False)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, metadata={"Software": "ADAPT synthetic example"})


def main() -> None:
    torch.set_num_threads(1)
    target, neighbor = synthetic_pair()
    result = fit_pair(target, neighbor)
    dx, dy = result.shift_xy.tolist()
    print(f"Estimated sampling offset: dx={dx:.2f}, dy={dy:.2f} pixels")
    print("Offset used to generate the pair: dx=4, dy=-3 pixels")
    path = Path("outputs/pair.png")
    plot_pair(target, neighbor, result, path)
    print(f"Figure: {path}")


if __name__ == "__main__":
    main()
