# `plotting/plot_ampsweep_polarizations.py`

All three polarizations at **both** spectral lines across a coupled amplitude sweep of `block_iso_gain/02`. The design carries two channels with no shared polarization or wavelength:

| channel | line | drive | orders |
|---|---|---|---|
| signal | Ey at 0.55 µm | driven directly | odd in the drive |
| pump | Ez at 0.45 µm | fixed source | even, through population depletion |

A single-wavelength readout cannot see both, so this script reads `monitor_2`, which keeps all 61 wavelengths, and plots each line separately. The third panel is the local log–log slope, where the parity shows: the signal starts near 1 (linear amplification), compresses as it burns the inversion, and returns toward 1 once the gain is exhausted; the pump depletion starts near 2 (intensity) and falls as higher even orders enter with opposite sign.

## Command line

```text
python plotting/plot_ampsweep_polarizations.py [--path PATH] [--stem STEM]
       [--lams SIGNAL PUMP] [--baseline BASELINE] [--out OUT]
```

| flag | default | meaning |
|---|---|---|
| `--path` | `/home/ziga/Orion/resevoir/data/reservoir_types/block_iso_gain/02` | design directory |
| `--stem` | `amp_sweep_coupled` | parts are read from `datasets/<stem>.npz.parts/part_*.npz` |
| `--lams` | `0.55 0.45` | signal line, then pump line (µm) |
| `--baseline` | `None` | pump-only `monitor_2` npz (A = 0); default is the lowest drive |
| `--out` | `<repo>/data/reservoir_types/ampsweep_polarizations_02.png` | figure path |

**Inputs:** parts with `inp`, `m2_freqs`, `m2_Ex`, `m2_Ey`, `m2_Ez`; the baseline with `freqs` and `Ez`.
**Outputs:** `<out>` (160 dpi) and `<out>.pdf`; a table of ‖E‖ per component and line per drive.

```bash
python plotting/plot_ampsweep_polarizations.py --path <design> --stem amp_sweep_coupled
```

![Polarizations at both lines](img/ampsweep_polarizations_02.png)

*Example output `ampsweep_polarizations_02.png` (2026-08-11).*

## Functions

### `main`

```python
main() -> None
```

Builds `V[n_lvl, 2 lines, 3 comps]` of ‖m2_c[line]‖, draws one panel per line and the slope panel (`np.gradient` of log Ey and of log depletion against log A; depletion only where positive).

## Notes

- Without `--baseline` the lowest drive is the reference, so its depletion is 0 and it drops out of the slope curve.
- The suptitle is fixed text naming `block_iso_gain/02 coupled`.
