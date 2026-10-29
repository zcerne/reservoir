# `plotting/plot_ampsweep_in_vs_out.py`

Input against output intensity across an amplitude sweep, per polarization, for the signal (Ex² + Ey²) and the total. Output intensity is \|E\|² summed over the whole 61-wavelength comb and over the far-field points: one number per polarization per drive. Input intensity is the injected A² (the sweep drives one uniform strip, so A is the whole input).

A linear medium puts every curve on a slope-1 line. Ez **is the pump** with a fixed source, so it does not follow the input; it falls, because the signal depletes the inversion the pump is absorbed by. Two polarizations rising sublinearly and one falling is the signature of the coupled design.

## Command line

```text
python plotting/plot_ampsweep_in_vs_out.py --sweep SWEEP [--n-lam N_LAM]
       [--n-points N_POINTS] [--sensor {n2f,monitor_2}] [--out OUT]
```

| flag | default | meaning |
|---|---|---|
| `--sweep` | **required** | assembled sweep npz |
| `--n-lam` | `61` | comb wavelengths (n2f) |
| `--n-points` | `200` | far-field points (n2f) |
| `--sensor` | `n2f` | `n2f`: `outputs`, packed `[Ex | Ey | Ez] × n_lam × n_pts`; `monitor_2`: `m2_Ex`, `m2_Ey`, `m2_Ez` |
| `--out` | `<repo>/data/reservoir_types/ampsweep_in_vs_out_02.png` | figure path |

**Outputs:** `<out>` (160 dpi) and `<out>.pdf`; a table of every intensity per drive, the local log–log slope of the signal and the pump share of the total.

```bash
python plotting/plot_ampsweep_in_vs_out.py --sweep <amp_sweep_alllam.npz>
python plotting/plot_ampsweep_in_vs_out.py --sweep <amp_sweep_alllam.npz> --sensor monitor_2 \
    --out data/reservoir_types/ampsweep_in_vs_out_02_monitor2.png
```

## Functions

### `main`

```python
main() -> None
```

One log–log panel of \|Ex\|², \|Ey\|², \|Ez\|², signal and total against A², with a slope-1 reference anchored on the **signal** at the lowest drive (a constant pump term in the total drags its slope toward zero however linear the signal is).

## Notes

- The title ("block_iso_gain/02 — in vs out, coupled pump-probe") and the y label ("summed over 61 wavelengths") are fixed text, whatever `--n-lam` is.
- The Ez annotation points at the second-to-last drive, so the sweep needs at least three drives.
