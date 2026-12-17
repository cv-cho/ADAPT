# ADAPT: Adaptive Discrepancy Alignment for Pretraining-Free Test-Time Low-Dose CT Restoration

**Jaehyun Cho, Hyensoo Jang, YoungJoon Yoo** | AAAI 2027

ADAPT restores a low-dose CT slice at test time using only the noisy target and its neighbors. A vessel may shift between slices or disappear from the imaging plane altogether. ADAPT estimates the discrepancy that remains after alignment and uses it both to guide registration and to weight the contribution of each neighbor during denoising.

![LIDC-IDRI chest CT with a boxed region and corresponding crops from three baselines, two ADAPT settings and the normal-dose reference](assets/lidc-comparison.png)

**LIDC-IDRI, 12,500 photons** · Figure 4 (right) from the paper. The low-dose input was simulated from a chest CT scan. The bottom row shows ADAPT fitted from scratch with one neighbor (S), ADAPT with Adaptive Transfer and two neighbors (AT), and the normal-dose reference (NDCT). [Image credit](assets/ATTRIBUTION.md)

## Single-target optimization

This repository implements the core ADAPT updates in PyTorch. A residual CNN estimates anatomy across slices, and a coordinate network predicts a stationary velocity field for each neighbor. Both networks are fitted from scratch to the noisy observations.

| Paper | Implementation |
| --- | --- |
| Eqs. (3) and (4) | [Denoiser and offset-conditioned velocity field](adapt/models.py) |
| Eq. (4) | [Forward and reverse pull fields via scaling and squaring](adapt/geometry.py) |
| Eqs. (5) to (7) | [Sparse innovation, bidirectional registration and weighted restoration](adapt/objective.py) |
| Algorithm 1 | [Alternating updates, EMA and checkpoint selection](adapt/solver.py) |

The [algorithm notes](docs/algorithm.md) describe the coordinate conventions, gradient paths and stopping rule.

## Run

Use Python 3.10 or newer and a CPU installation of PyTorch.

```bash
python -m pip install -r requirements.txt
python run.py --slices 3 --output outputs/three
python run.py --slices 2 --output outputs/two
```

The runner builds a synthetic stack with smooth motion and two disks that have no matching counterpart. The three-slice fit uses offsets −1 and +1. The two-slice fit uses only +1.

Each run writes a configuration and the selected update to `run.json`, per-update diagnostics to `trace.csv`, and one figure per support. Inspect the signed innovation and the denoising weight side by side: the two disks have opposite signs, but both receive low weight.

### Separate the two roles of the innovation

Use a fixed update budget and the same seed to isolate the effect of each term.

```bash
python run.py --fixed --steps 100 --output outputs/both
python run.py --fixed --steps 100 --no-correction --output outputs/weighting
python run.py --fixed --steps 100 --no-weighting --output outputs/correction
python run.py --fixed --steps 100 --no-correction --no-weighting --output outputs/neither
```

### Scope

This release uses compact networks, a single resolution and normalized intensities. The paper's CT results above use the full experimental pipeline, including noise calibration and, for AT, cross-slice weight transfer. Clinical data preparation, volume processing and benchmark configurations are outside this release.

### Tests

```bash
python -m unittest discover -s tests -v
```
