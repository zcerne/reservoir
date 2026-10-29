# `m2_covariance_PCA`

`characterization/m2_covariance_PCA.py` — **MODES method C**: model-free
output-covariance PCA. It asks how many dimensions the set of output fields
spans, without assuming linearity. A linear map cannot produce more output
dimensions than the input has; a nonlinear one can, so the ratio of output to
input effective dimension (`expansion_ratio`) is a nonlinear-lift signature.

Used by [`Validator.modes`](class_reservoir_validator.md#modes),
[`run_three_reservoirs`](run_three_reservoirs.md) (imported there under the
old name `c_covariance_PCA`, which no longer exists) and
[`plot_all_results`](plot_all_results.md) (same stale import). Formulas:
[Theory](../../theory/characterization.md#m2-output-covariance-pca).

## Functions

### `covariance_pca`

```python
covariance_pca(data, thresh=0.01, var_targets=(0.90, 0.99)) -> dict
```

| name | type | default | meaning |
|---|---|---|---|
| `data` | dict | — | `data["outputs"]`: `(n_samples, ...)`, one output per probe, flattened after axis 0. Optional `data["inputs"]` (same probe count) adds the input-side PCA and `expansion_ratio`. |
| `thresh` | float | `0.01` | bar for `n_significant`, as a fraction of the largest eigenvalue. |
| `var_targets` | tuple of float | `(0.90, 0.99)` | cumulative explained-variance levels for `cum_counts`. |

**Returns:**

| key | meaning |
|---|---|
| `eigenvalues` | covariance eigenvalues $\lambda_k=\sigma_k^2/(n-1)$, descending |
| `explained_var_ratio` | $\lambda_k/\sum\lambda$ |
| `n_eff` | participation ratio $(\sum\lambda)^2/\sum\lambda^2$ |
| `n_significant` | $\#\{\lambda_k\ge \texttt{thresh}\cdot\lambda_1\}$ |
| `cum_counts` | `{target: k}`, smallest `k` whose cumulative ratio reaches `target` (`searchsorted + 1`) |
| `components` | up to 8 leading principal directions reshaped to the output field shape |
| `mean_field` | mean output, field shape |
| `n_samples`, `f_out` | probe count, features per output |
| `in_n_eff`, `in_f`, `expansion_ratio` | only with `inputs`: input participation ratio, input features, `n_eff / in_n_eff` |

!!! note
    `report()` prints the threshold as a hard-coded `1%`, whatever `thresh`
    was used.

### `report`

```python
report(res) -> str
```

Summary: probes and `f_out`; top-8 eigenvalues and ratios; `n_eff`;
`n_significant`; `cum_counts`; and, if present, the input `n_eff` and the
expansion ratio (">1 = nonlinear feature lift").

## Internal helpers

| name | what it does |
|---|---|
| `_pca_spectrum(Y, thresh, var_targets, n_keep=8)` | centres `Y`, takes two SVDs (values only, then with vectors) and returns `(eig, evr, n_eff, n_sig, comps, cum_counts, mean)`; `comps = Vh[:k].conj()` with `k = min(n_keep, n, f)`. |

## Example

```python
from m2_covariance_PCA import covariance_pca, report
res = covariance_pca({"inputs": Ein, "outputs": abs(Eout) ** 2})
print(report(res))
```

## Recorded results

- Director vs Q-tensor (2D, 4 inputs): $|E|^2$ expansion ratio 1.68 vs 1.94, post-detection $n_\text{eff}$ 6.3 vs 7.1 (`RC - How good is reservoir` §4).
- Cached `stats_data/modes.npz` on the field data: `01_2D_director` $n_\text{eff}$ 3.871, expansion 0.993; `02_2D_Q_tensor` 3.687, 0.946.
