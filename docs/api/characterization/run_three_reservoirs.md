# `run_three_reservoirs`

`characterization/run_three_reservoirs.py` — characterizes three operators with
MODES method A ([`best_linear_approx`](m1_best_linear_approx.md)) and method C
([`covariance_pca`](m2_covariance_PCA.md)): an identity reservoir (100 → 100),
the single-pass 2D LC reservoir and the MNIST reservoir. Each is probed with
random complex inputs and analysed on the **field** output $E_\text{out}=GE_\text{in}$
(linear) and the **intensity** $|E_\text{out}|^2$ (the readout, nonlinear).

!!! note
    The stale `c_covariance_PCA` import was renamed to `m2_covariance_PCA` in
    commit `95fc2db`. The T-matrix inputs below come from the removed
    `class_simulation_T` pipeline; stored ones still load.

## Command line

```bash
python characterization/run_three_reservoirs.py
```

No flags. `RES = ~/Orion/resevoir/data`. Inputs:
`<RES>/test2D/simulation_T/T_matrix.npz`, `<RES>/source_mnist/simulation_T/T_matrix.npz`
(key `T_Ey`, skipped if missing). Output: printed table per operator and
`~/Orion/resevoir/data/reservoir_characterization.png` (2 × 2: SVD spectra of
field and intensity, PCA spectra of field and intensity).

## Functions

### `operators`

```python
operators() -> dict
```

`{"identity (100)": eye(100), "single-pass 2D (test2D)": T, "MNIST (source_mnist)": T}`
(entries only for existing files).

### `characterize`

```python
characterize(name, G, n_samples) -> dict
```

Draws `n_samples` complex Gaussian probes, forms field and intensity outputs,
runs `best_linear_approx(..., test_frac=0.3)` and `covariance_pca` on both, and
prints `n_eff`, `n_significant`, rank, cond and $1-R^2$ (method A) and output
`n_eff`, input `n_eff`, expansion (method C). Returns
`dict(name, a_f, a_i, c_f, c_i, in_neff)`.

### `main`

```python
main() -> int
```

`n_samples = max(60, 3·n_in + 20)` per operator; plots the four spectra,
normalized to the first value, at most 220 entries.

## Internal helpers

| name | what it does |
|---|---|
| `_spec(ax, vals, label, color)` | semilog plot of `vals / vals[0]` (first 220 entries, `+1e-12`) |

## Recorded output

The cached figure from 2026-06-26 (before the rename):

![three reservoirs](img/reservoir_characterization.png)
