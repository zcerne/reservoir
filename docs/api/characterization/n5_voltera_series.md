# `n5_voltera_series`

`characterization/n5_voltera_series.py` — **NONLINEARITY method E**,
Volterra-series kernels: fit
$E_\text{out}=G_1E+G_2(E\otimes E)+G_3(E\otimes E\otimes E)+\dots$ by least
squares on polynomial features of the augmented input $a=[E, E^*]$, and report
on a held-out split how much variance each polynomial order adds. With the
conjugate included, $|E|^2=\sum_k E_kE_k^*$ is a degree-2 monomial, so the
$|E|^2$ readout is exactly order 2 in this basis.

Dataset: `ipc.npz`. Used by [`Validator.volterra`](class_reservoir_validator.md#volterra)
(`degree=2`). Formula: [Theory](../../theory/characterization.md#n5-volterra-series).

## Functions

### `volterra_series`

```python
volterra_series(data, degree=2, include_conj=True, test_frac=0.3, rcond=None, seed=0) -> dict
```

| name | type | default | meaning |
|---|---|---|---|
| `data` | dict | — | `inputs` `(M, K)` (must be 2-D), `outputs` `(M, ...)` (flattened) |
| `degree` | int | `2` | highest Volterra order fitted |
| `include_conj` | bool | `True` | use $[E, E^*]$ (needed to represent $\lvert E\rvert^2$) |
| `test_frac` | float | `0.3` | held-out fraction, must be `> 0` (`ValueError`) |
| `rcond` | float or `None` | `None` | `pinv` cut-off |
| `seed` | int | `0` | split seed (one split, no repeats) |

Nested fits use all feature columns of degree ≤ d, for d = 0 … `degree`:
$R^2(d)=1-\lVert Y_\text{te}-\hat Y^{(\le d)}_\text{te}\rVert^2/\lVert Y_\text{te}-\bar Y_\text{tr}\rVert^2$.

**Returns:**

| key | meaning |
|---|---|
| `r2_by_maxdeg` | `{d: R²(d)}` for d = 0 … `degree` |
| `gain_by_order` | `{d: R²(d) − R²(d−1)}` for d ≥ 1 |
| `kernel_energy` | `{d: energy}`, $\sum\lvert W_d\rvert^2$ of the degree-d columns of the full-degree fit |
| `linear_fraction` | $\max(g_1,0)/\sum_d\max(g_d,0)$ |
| `nonlinear_fraction` | $\sum_{d\ge2}\max(g_d,0)/\sum_d\max(g_d,0)$ |
| `max_order` | largest d ≥ 2 with $g_d>10^{-6}$, else 1 |
| `n`, `n_features`, `degree` | probe count, number of feature columns, degree |
| `linear` | `nonlinear_fraction < 1e-6` |

!!! warning
    The feature count grows as $\sum_{d\le D}\binom{2K+d-1}{d}$; for $K=4$,
    $D=2$ it is 45 columns, for $D=3$ 165. Keep the probe count well above it.
    The constant column means an affine offset counts as order 0, not as
    nonlinearity (cached `05_linearNN`: linear fraction 1.0).

### `report`

```python
report(res) -> str
```

Degree, probe and feature counts; held-out $R^2$ by maximum degree; variance
gain by order; linear and nonlinear fractions; verdict.

## Internal helpers

| name | what it does |
|---|---|
| `_poly_features(X, degree, include_conj=True)` | returns `(Phi, degs)`: a constant column, then every monomial of the augmented vector (combinations with replacement of its indices) up to `degree`, complex; `degs` holds each column's degree |

## Recorded results

Cached `n5_field.npz`: `01_2D_director` and `02_2D_Q_tensor` field linear
fraction 1.0 (max order 1), intensity nonlinear fraction 1.0 (max order 2).
`06_nonlinearNN`: linear fraction 0.9993, max order 2.
