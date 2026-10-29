# `n2_linear_residual`

`characterization/n2_linear_residual.py` — **NONLINEARITY method B**, the
held-out linear residual $1-R^2$: fit the best linear map on a training split
and report the output variance no linear map explains on the test split.
Needs only a plain `{inputs, outputs}` probe set (one forward run per probe).

Dataset: `ipc.npz` from [`generate_ipc_data.py`](../data_gen/generate_ipc_data.md).
Used by [`Validator.linear_residual`](class_reservoir_validator.md#linear_residual).
Formula: [Theory](../../theory/characterization.md#n2-held-out-linear-residual).

## Functions

### `linear_residual`

```python
linear_residual(data, test_frac=0.3, n_repeats=5, rcond=None, seed=0) -> dict
```

| name | type | default | meaning |
|---|---|---|---|
| `data` | dict | — | `inputs` `(N, ...)`, `outputs` `(N, ...)`; flattened after axis 0 |
| `test_frac` | float | `0.3` | held-out fraction; must be `> 0` (else `ValueError`) |
| `n_repeats` | int | `5` | random train/test splits averaged |
| `rcond` | float or `None` | `None` | `pinv` cut-off |
| `seed` | int | `0` | RNG seed (one generator for all repeats) |

Per repeat: $G=Y_\text{tr}^{T}\,(X_\text{tr}^{T})^{+}$,
$1-R^2 = \lVert Y_\text{te}-\hat Y_\text{te}\rVert^2/\lVert Y_\text{te}-\bar Y_\text{tr}\rVert^2$
(`n_te = max(1, round(N*test_frac))`). Raises `ValueError` if the probe
counts differ.

**Returns:** `residual_fraction` (mean), `r2` (1 − mean), `residual_std`,
`per_repeat`, `n`, `f_in`, `f_out`, `test_frac`, `linear` (mean < 1e-6),
`underdetermined` (`n_train <= f_in`).

!!! warning
    - No intercept: an affine map reads as nonlinear (cached `05_linearNN`: 0.238).
    - Values above 1 are possible ("worse than predicting the training mean"); the $|E|^2$ readout of a passive LC reservoir gives about 2.2–2.3.

### `report`

```python
report(res) -> str
```

Probe/feature counts and `test_frac`, the residual with its std and verdict,
and an "underdetermined" warning line when it applies.

## Recorded results

- Passive LC, field: $\approx 10^{-31}$; $|E|^2$: $\approx 2$–3 (`RC - How good is reservoir` §2B).
- Cached `n2_field.npz`: `01_2D_director` field 0.0 / intensity 2.24; `02_2D_Q_tensor` 0.0 / 2.21. `06_nonlinearNN` (real state): 11.83.
