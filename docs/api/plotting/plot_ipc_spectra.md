# `plotting/plot_ipc_spectra.py`

Output intensity spectrum of an IPC probe set, per polarization, one curve per drive set. Each npz is `{inputs, outputs}` with `outputs` the near2far readout of the whole comb, packed component-major as `[Ex | Ey | Ez]`, each block `n_lam` wavelengths × `n_points` far-field samples.

For each wavelength, the intensity is the sum of \|E\|² over the far-field points. The curve is the median over probes and the band the 10–90 % range. The band is wide by construction, because the drive itself varies from probe to probe.

!!! note "Wavelength order"
    The readout is stored in ascending **frequency**, so inside each block the wavelength runs from 0.6 down to 0.4. The script rebuilds λ = 1/linspace(1/λ_max, 1/λ_min, n_lam) and sorts by wavelength before plotting; plotting as stored would mirror the spectrum.

## Command line

```text
python plotting/plot_ipc_spectra.py --sets SETS [SETS ...] [--n-lam N_LAM]
       [--n-points N_POINTS] [--lam-range LO HI] [--out OUT]
```

| flag | default | meaning |
|---|---|---|
| `--sets` | **required** | `label=path` pairs |
| `--n-lam` | `61` | wavelengths per component block |
| `--n-points` | `200` | far-field points per wavelength |
| `--lam-range` | `0.4 0.6` | comb wavelength range (µm) |
| `--out` | `<repo>/data/reservoir_types/ipc_spectra_a100_vs_a20.png` | figure path |

**Outputs:** `<out>` (160 dpi) and `<out>.pdf`. Prints, per set and component, the peak wavelength and the median intensity at 0.45 and 0.55 µm.

```bash
python plotting/plot_ipc_spectra.py --sets a100=<npz> a20=<npz>
```

## Functions

### `load`

```python
load(path, n_lam, n_pts) -> dict
```

`{"Ex", "Ey", "Ez"}` → `(n_probes, n_lam)` arrays of \|E\|² summed over the far-field points, in stored (frequency) order.

### `main`

```python
main() -> None
```

Three panels (Ex, Ey, Ez), log y, dotted lines at 0.45 µm ("pump") and 0.55 µm ("signal").

## Module constants

`COMPS = ["Ex", "Ey", "Ez"]`, `COLORS` (four hues, cycled).

## Gotchas

- The suptitle is fixed text, "block_iso_gain/02 — output spectrum per polarization …", and the y label says "median over 1000 probes", whatever data are passed.
- The pump/signal markers are fixed at 0.45 and 0.55 µm.
- `--n-lam`, `--n-points` and `--lam-range` must match how the dataset was written; nothing checks that `outputs` has `3 · n_lam · n_points` columns.
