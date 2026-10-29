# `plotting/plot_ipc_summed_intensity.py`

IPC degree spectrum for a **wavelength-summed** intensity readout: what a spectrally blind detector sees. The comb readout `[Ex | Ey | Ez] × n_lam × n_points` is reduced to \|E\|² summed over wavelength, one number per far-field point per component (3 × 200 = 600 features instead of 3 × 61 × 200 = 36 600). By Parseval this sum is the time-integrated in-band energy; the comb is uniform in frequency, so no per-bin weighting is needed.

Summing keeps the parity: every \|E(λ)\|² is even in the drive amplitude, so the odd degrees stay exactly zero under amplitude encoding. What summing costs is the spectral structure, which is what the comparison with the per-wavelength readout measures.

## Command line

```text
python plotting/plot_ipc_summed_intensity.py --sets SETS [SETS ...]
       [--n-lam N_LAM] [--n-points N_POINTS] [--max-degree MAX_DEGREE]
       [--title TITLE] [--out OUT]
```

| flag | default | meaning |
|---|---|---|
| `--sets` | **required** | `label=path` pairs; each npz has `inputs`, `outputs` |
| `--n-lam` | `61` | wavelengths per component block |
| `--n-points` | `200` | far-field points per wavelength |
| `--max-degree` | `5` | highest target degree |
| `--title` | `"wavelength-summed intensity readout"` | axes title |
| `--out` | `<repo>/data/reservoir_types/ipc_summed_intensity.png` | figure path |

**Outputs:** `<out>` (160 dpi) and `<out>.pdf`; a table of feature count, channels kept, total and per-degree IPC per set.

```bash
python plotting/plot_ipc_summed_intensity.py --sets a100=<npz> a20=<npz>
```

## Functions

### `summed_intensity`

```python
summed_intensity(X, n_lam, n_pts) -> np.ndarray
```

`(M, 3 · n_pts)`: for each of the three component blocks, \|E\|² summed over the wavelength axis, concatenated.

### `main`

```python
main() -> None
```

For each set: `summed_intensity` → [`_reduce_state`](plot_ipc_by_drive.md#internal-helpers) → `n6.dambre_ipc(max_degree=…, max_features=…)`. One grouped bar chart over degrees, one bar per set (bar width `0.8 / n_sets`), values annotated.

## Gotchas

- The function assumes exactly three component blocks (`range(3)`).
