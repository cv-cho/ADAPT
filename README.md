# ADAPT: Adaptive Discrepancy Alignment for Pretraining-Free Test-Time Low-Dose CT Restoration

**Jaehyun Cho, Hyensoo Jang, YoungJoon Yoo** | AAAI 2027

ADAPT restores a low-dose CT slice at test time using only the noisy target and its neighbors. A vessel may shift between slices or disappear from the imaging plane altogether. ADAPT estimates the discrepancy that remains after alignment and uses it both to guide registration and to weight the contribution of each neighbor during denoising.

![LIDC-IDRI chest CT with a boxed region and corresponding crops from three baselines, two ADAPT settings and the normal-dose reference](assets/lidc-comparison.png)

**LIDC-IDRI, 12,500 photons** · Figure 4 (right) from the paper. The low-dose input was simulated from a chest CT scan. The bottom row shows ADAPT fitted from scratch with one neighbor (S), ADAPT with Adaptive Transfer and two neighbors (AT), and the normal-dose reference (NDCT). [Image credit](assets/ATTRIBUTION.md)

## Exploring the ADAPT update loop

The companion code follows a single pair of slices through alternating registration and denoising updates. Two disks appear in different slices, while the surrounding shapes share a known displacement. This makes it easy to see which differences disappear with alignment and which remain.

```bash
python -m pip install -r requirements.txt
python demo.py
```

The example runs on CPU with Python 3.10 or newer. It generates the synthetic pair locally, estimates the displacement and saves the intermediate maps and filtered target to `outputs/pair.png`.

### What to look for

- **Alignment.** The estimated sampling offset should be close to `(4, -3)` pixels. Only the two noisy images enter the fit.
- **Signed innovation.** The target-only disk appears blue and the neighbor-only disk red. Subtracting this signed residual component reduces the influence of both disks on the alignment.
- **Reliability.** Both disks receive low weights. The filter learns less from the neighbor at these locations, regardless of the sign of the discrepancy.

[demo.py](demo.py) builds and plots the pair. [discrepancy.py](discrepancy.py) contains the two updates. For this example, a translation and a symmetric 5 x 5 filter take the place of the deformation and denoising networks. The CT comparison above comes from the full experimental pipeline, which is separate from this example.

### Tests

```bash
python -m unittest -v test_discrepancy
```
