# `m1_best_linear_approx`

`characterization/m1_best_linear_approx.py` — **MODES method A**: the best
linear approximation (BLA) of a black-box reservoir and its SVD. The fitted
operator $G$ is Miller's input→output coupling operator (the same object as the
T-matrix); its singular values are the independent channels. A held-out
residual doubles as a nonlinearity measure (the same quantity as
[`n2`](n2_linear_residual.md), single split).

Used by [`Validator.modes`](class_reservoir_validator.md#modes) (with
`test_frac=0.3`), [`compare_director_vs_qtensor`](compare_director_vs_qtensor.md),
[`run_three_reservoirs`](run_three_reservoirs.md) and
[`plot_all_results`](plot_all_results.md). Formulas:
[Theory → MODES](../../theory/characterization.md#m1-best-linear-approximation-and-svd).

## Functions

### `best_linear_approx`

```python
best_linear_approx(data, n_modes=None, test_frac=0.0, rcond=None, seed=0) -> dict
```

| name | type | default | meaning |
|---|---|---|---|
| `data` | dict | — | `data["inputs"]`, `data["outputs"]`: arrays with the probe index on axis 0. Everything after axis 0 is flattened, so 2D/3D fields, `(n, n_y, 3)` or `(n, n_y, n_z, 3)`, and plain `(n, K)` all work; input and output shapes may differ. Complex or real. |
| `n_modes` | int or `None` | `None` | number of singular vectors returned in `input_modes` / `output_modes` (all when `None`). |
| `test_frac` | float | `0.0` | if `> 0`: fit on a random `1 - test_frac` of the probes and score $1-R^2$ on the rest (`residual_fraction`). With `0` no residual is computed. |
| `rcond` | float or `None` | `None` | cut-off passed to `np.linalg.pinv` (numpy default when `None`). |
| `seed` | int | `0` | RNG seed of the train/test permutation. |

Raises `ValueError` if `inputs` and `outputs` differ on axis 0.

**Algorithm.** With $X\in\mathbb C^{f_\text{in}\times n}$ and
$Y\in\mathbb C^{f_\text{out}\times n}$ (columns = probes):
$G = Y X^{+}$ on **all** probes, then $G = U\,\mathrm{diag}(s)\,V^H$.
The held-out residual uses a separate fit $G_\text{tr}$ on the training split:
$1-R^2 = \lVert Y_\text{te}-G_\text{tr}X_\text{te}\rVert_F^2 /
\lVert Y_\text{te}-\bar Y_\text{tr}\rVert_F^2$, with
`n_te = max(1, round(n * test_frac))`.

**Returns** a dict:

| key | meaning |
|---|---|
| `G` | `(f_out, f_in)` fitted operator |
| `s` | singular values, descending |
| `power` | $s_j^2/s_1^2$ |
| `n_eff` | participation ratio $(\sum s_j^2)^2/\sum s_j^4$ |
| `sum_rule`, `throughput` | both $\sum_{ij}\lvert G_{ij}\rvert^2=\sum_j s_j^2$ |
| `cond` | $s_1/s_\text{min}$ (`inf` if $s_\text{min}=0$) |
| `n_significant` | $\#\{s_j^2 \ge 0.01\,s_1^2\}$ |
| `rank` | $\#\{s_j > 10^{-9}s_1\}$ |
| `n_inputs`, `f_in`, `f_out` | probe count and feature counts |
| `U`, `Vh` | SVD factors |
| `input_modes` | `Vh[:k].conj()` reshaped to `(k,) + input shape` (Miller's $\psi_S$) |
| `output_modes` | `U[:, :k].T` reshaped to `(k,) + output shape` ($\phi_R$) |
| `residual_fraction` | held-out $1-R^2$, or `None` when `test_frac == 0` |

!!! warning "Gotchas"
    - With `test_frac=0` and $n \le f_\text{in}$ the fit is exact and tells you nothing about nonlinearity; use `test_frac > 0`.
    - There is no intercept column: an affine map ($y = Gx + b$) shows a non-zero residual. The cached `05_linearNN` (identity activation with bias) gives `residual_fraction` 0.245.
    - `G` has shape `(f_out, f_in)`; for a far-field map of 800 points and 4 inputs that is `(802, 4)` and the rank is at most 4.

### `report`

```python
report(res) -> str
```

Multi-line summary: probes, `f_in`, `f_out`, rank; top-8 singular values and
`power`; `n_eff`; `n_significant`; `sum_rule`; `throughput`; condition number;
held-out $1-R^2$ or the hint "pass test_frac>0".

## Example

```python
import numpy as np
from m1_best_linear_approx import best_linear_approx, report
rng = np.random.default_rng(0)
G = rng.normal(size=(50, 4)) + 1j * rng.normal(size=(50, 4))
X = rng.normal(size=(200, 4)) + 1j * rng.normal(size=(200, 4))
res = best_linear_approx({"inputs": X, "outputs": X @ G.T}, test_frac=0.3)
print(report(res))   # rank 4, residual ~ 0 (linear map)
```

## Recorded results

- Director vs Q-tensor, same 2D 4-input geometry: field $n_\text{eff}$ 3.96 / 3.83, cond 1.2 / 1.3, held-out $1-R^2$ 6e-31 for both (`RC - How good is reservoir` §4).
- Cached `stats_data/modes.npz`: `01_2D_director` rank 4, $n_\text{eff}$ 3.977, cond 1.09, residual 2.3e-29; `02_2D_Q_tensor` rank 4, 3.826, 1.35, 3.0e-29.
