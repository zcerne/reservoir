# `plotting/plot_sweep64_harmonics.py`

Nonlinearity of a 64-pair amplitude sweep by the harmonics method, for the Nd:YAG `signal_modulation` designs (`design01c_sweep64`, `design03c_sweep64`, `design03d_sweep64`). It reads `datasets/harmonics.npz` (64 static CW runs; channel 0 driven as cos(3t_j), channel 1 as cos(5t_j)), picks **one optical bin** of `monitor_2`'s comb, DFTs the 64 outputs over the sweep index, and classifies the bins with [`n4.harmonic_specter`](../characterization/n4_harmonics_distortion.md#harmonic_specter), the same code that scores the reservoir designs.

The analysis is **per output polarization**. In an isotropic 2-D medium Ey and Ez do not mix linearly, so the only way channel 0's tone can reach the Ez output is through the shared inversion (one polarization burns gain the other sees). In the Ez output, bin 5 is its own drive; bins 1, 7, 11 … are intermods that use tone 3, i.e. cross-channel products with essentially no linear background.

Built-in controls (reported):

- **Odd only.** Saturation depends on intensity, so the gain is modulated at even multiples of the drives and the output products are odd. Significant even-order power points to an intensity readout sneaking in, or a genuine even-order process.
- **Zero-drive background.** Sweep points where both drives pass through zero (t = π/2, 3π/2 for tones 3 and 5) measure what reaches the readout bin with no drive, mainly the CW 808 nm pump's spectral skirt. It is constant over the sweep, so it lands in bin 0 only: a non-zero DC bin is expected and is **not** evidence of even-order nonlinearity. Bins 2, 4, 6 … remain the clean control.

When both sweep sources drive the **same** component (two spatial Ey strips), "own vs other" polarization does not exist; the mixing certificate is then the intermod family only (bins that need both tones in one term).

## Command line

```text
python plotting/plot_sweep64_harmonics.py <design_dir> <out.png> [lam]
```

Positional arguments only (`sys.argv`):

| position | default | meaning |
|---|---|---|
| 1 `design_dir` | **required** | design folder |
| 2 `out.png` | **required** | figure path (directories created) |
| 3 `lam` | `1.064` | readout wavelength (µm) |

**Inputs:** `<design>/simulation_data.json` (`monitor_2.lam_range`, `monitor_2.n_lam`, `sweep_sources`, and each sweep source's `component`, default `Ey`); `<design>/datasets/harmonics.npz` with `components`, `tones`, `outputs`, `inputs` (complex `amps·exp(i·tone·t)`), `amps`.

`outputs` is `(64, n_comp · n_lam · n_pts)`: one block per component, each reshaped to `(n_lam, n_pts)`; the chosen bin `k` is sliced out.

**Output:** `<out.png>` (140 dpi): one panel per output component, log power per sweep-DFT bin (bins up to 4 × the highest tone), coloured by class (dc, fundamental, harmonic, intermod, other) and labelled. The panel title gives the cross-channel (or intermod) power relative to the fundamental. A table with fundamental, harmonic, intermod, cross, even and DC power (and ratios to the fundamental) and the zero-drive pedestal is printed.

```bash
# as suggested in scripts/slurm_sweep64_lips.sh
python plotting/plot_sweep64_harmonics.py data/signal_modulation/design01c_sweep64 \
    data/signal_modulation/design01c_sweep64/figures/sweep64_harmonics.png
```

## Notes

- The comb is built **linearly in frequency** between 1/λ_max and 1/λ_min (as SimpleSim's `add_flux` does); the bin is picked on that grid. Picking on a wavelength grid lands on the wrong line.
- Zero-drive points are detected from the **real part** of `inputs` (the source casts the complex amplitude to real, so e^{iωt} drives as cos ωt); `|inputs|` would read every row as full drive.
- If the fundamental power at the bin is below 1e-12 of the total, all ratios are suppressed and a message explains that the drive never reached the readout.
- `other = 1 - own` assumes exactly two sweep channels.
