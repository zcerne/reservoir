# `plotting/plot_kr_gr_spectra.py`

Kernel-rank (KR) and generalisation-rank (GR) singular spectra, one curve per design. Legenstein & Maass (2007) predict computational performance by KR − GR: the kernel spectrum counts directions the reservoir reaches with *different* inputs, the generalisation spectrum counts directions it wanders into when the *same* input is merely jittered.

The number quoted per curve is the participation dimension

$$D = \exp\Big(-\sum_i v_i \ln v_i\Big), \qquad v_i = \frac{s_i^2}{\sum_j s_j^2},$$

the perplexity of the variance spectrum. It is used instead of a thresholded rank because these spectra decay smoothly over ~70 directions, so any numeric rank would be set by the tolerance.

!!! warning "The dotted vertical line"
    With `n_sources` real drive amplitudes the linear response spans at most `n_sources` directions, so variance **beyond** that index is necessarily nonlinear. The converse does not hold: nonlinearity along the linear directions (gain saturation) falls inside the leading block. The tail is a **lower bound** on nonlinearity. The module docstring quotes the measured split: 72 % (design 01) and 55 % (design 05) of the nonlinear power lies inside the leading four directions. The meaningful jitter quantity is `linear_alignment`, the fraction of each jitter cloud inside the linear response subspace.

## Command line

```text
python plotting/plot_kr_gr_spectra.py [--paths PATHS [PATHS ...]]
       [--labels LABELS [LABELS ...]] [--drive DRIVE]
       [--n-sources N_SOURCES] [--out OUT]
```

| flag | default | meaning |
|---|---|---|
| `--paths` | `/home/ziga/Lips_project/reservoir_runs/reservoir_types/block_iso_gain/01`, `/home/ziga/Lips_project/reservoir_runs/05_cav_4src` | reservoir directories holding `datasets/` |
| `--labels` | `"01 block + gain"`, `"05 cavity"` | legend labels; must match `--paths` in length (else `SystemExit`) |
| `--drive` | `100` | drive tag |
| `--n-sources` | `4` | input strip count; position of the dotted line |
| `--out` | `<repo>/data/reservoir_types/kr_gr_spectra_01_vs_05.png` | figure path |

**Inputs** per path: `datasets/ipc_4src_a<drive>.npz` (`outputs`, `inputs`; M distinct inputs → kernel spectrum) and `datasets/gr_4src_a<drive>.npz` (`outputs`, `base_id`; few bases × many jittered replicas → generalisation spectrum).

**Outputs:** `<out>` (160 dpi), `<out>.pdf`, and `stats_<out stem>.npz` beside it with `drive`, `n_sources` and `res` (a dict per label: `kernel_var`, `gr_var`, `kr_dim`, `gr_dim`, `cloud_radius`, `n_inputs`, `n_base`, `n_rep`, `path`, `nonlinear_power`, `linear_alignment`). A table of KR D, GR D, KR − GR, nonlinear power, jitter in the linear subspace and cloud radius is printed.

```bash
python plotting/plot_kr_gr_spectra.py
python plotting/plot_kr_gr_spectra.py --paths <dirA> <dirB> --labels A B --out fig.png
```

![KR and GR spectra](img/kr_gr_spectra_01_vs_05.png)

*Example output with the defaults (2026-08-11).*

## Module constants

| name | value |
|---|---|
| `RUNS` | `/home/ziga/Lips_project/reservoir_runs` |
| `DEFAULT_PATHS`, `DEFAULT_LABELS` | see the table above |
| `COLORS` | `["#0a6ebd", "#d1701a"]` (one hue per design, fixed order) |
| `N_SHOW` | `20` leading components drawn |

## Functions

### `features`

```python
features(out) -> np.ndarray
```

Complex readout → real `[Re | Im]` columns. A complex SVD would count a direction and its conjugate as one; the readout is a real linear map on Re and Im separately.

### `spectrum`

```python
spectrum(X) -> tuple[np.ndarray, float]
```

`(v, D)`: variance fractions of the centred rows of `X` (squared singular values over their sum) and the participation dimension.

### `load_member`

```python
load_member(npz_path, *keys) -> list[np.ndarray]
```

Reads only the named members of an npz (the files can be several GB).

### `linear_subspace`

```python
linear_subspace(U, X) -> tuple[np.ndarray, float]
```

Least-squares regression of the state on `[U, 1]`. Returns `QL`, an orthonormal basis of the span of the coefficient vectors (the linear image), and the nonlinear power fraction ‖residual‖² / ‖X − mean‖². The residual is orthogonal to the regressors, so total = linear + nonlinear variance holds to machine precision.

### `kernel_spectrum`

```python
kernel_spectrum(path, drive) -> tuple
```

`(v, D, M, QL, nonlinear)` from `ipc_4src_a<drive>.npz`.

### `generalisation_spectrum`

```python
generalisation_spectrum(path, drive, QL) -> tuple
```

From `gr_4src_a<drive>.npz`, per base input (`base_id`): spectrum of the replica cloud centred on its own mean, its D, the mean relative cloud radius ‖x − m‖/‖m‖, and the alignment Σ(D·QL)²/ΣD². Returns `(mean v[:N_SHOW], mean D, mean radius, n_bases, n_replicas, mean alignment)`.

### `main`

```python
main() -> None
```

Two panels (kernel, generalisation), log y, dotted line at `n_sources`; writes the figure, PDF and stats file.

## Gotchas

- `COLORS` has two entries and the loop zips over it, so only the first two `--paths` are processed and drawn.
- `n_rep` is the replica count of the **last** base only.
- `load_member` passes `mmap_mode=None`, so arrays are read fully into memory (no memory mapping); npz members are loaded one at a time anyway.
