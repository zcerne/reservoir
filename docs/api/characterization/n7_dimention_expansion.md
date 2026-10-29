# `n7_dimention_expansion`

`characterization/n7_dimention_expansion.py` — **NONLINEARITY method G**,
dimensionality expansion. A linear map $\mathbb C^K\to\mathbb C^M$ keeps the
output in a subspace of rank ≤ K; a nonlinear readout such as $|E|^2$ inflates
it (monomials $\mathrm{Re}(x_ix_j^*)$, $\mathrm{Im}(x_ix_j^*)$, …, up to about
$K^2+K$ dimensions). Two measures from one `ipc.npz`:

1. PCA of the output matrix: participation ratio, `d99`, spectrum.
2. Linear-fit $R^2(k)$: affine least squares on the first `k` input channels,
   held-out, for k = 1 … K. A linear system reaches $R^2\to1$ at k = K; $|E|^2$
   plateaus well below 1.

Used by [`Validator.dimension_expansion`](class_reservoir_validator.md#dimension_expansion).
Formula: [Theory](../../theory/characterization.md#n7-dimension-expansion).

## Functions

### `dimension_expansion`

```python
dimension_expansion(data, max_k=None, test_frac=0.3, n_repeats=5, seed=0) -> dict
```

| name | type | default | meaning |
|---|---|---|---|
| `data` | dict | — | `inputs` `(N, K)` (cast to float64), `outputs` `(N, M)` |
| `max_k` | int or `None` | `None` | largest input dimension tested (default K, clipped to K) |
| `test_frac` | float | `0.3` | held-out fraction, `n_te = int(N * test_frac)` |
| `n_repeats` | int | `5` | random splits per k |
| `seed` | int | `0` | RNG seed |

**Algorithm.** PCA: $\lambda=S^2$ of the centred outputs (no $1/(N-1)$),
dropping $\lambda\le10^{-30}$; $\mathrm{PR}=(\sum\lambda)^2/\sum\lambda^2$;
`d99 = searchsorted(cum, 0.99) + 1`. $R^2(k)$: `lstsq` on
$[X_{:, :k}, \mathbf 1]$ (the intercept was added in commit `18f792b` so that
affine maps read as linear), held-out $R^2$ clipped at 0 and averaged; a
`LinAlgError` counts as 0.

**Returns:** `pr`, `d99`, `eigenvalues` and `cum_explained` (first
`max(2K+2, min(20, len))` entries), `r2_vs_k` `{k: R²}`, `plateau_r2`
(= $R^2$ at `max_k`), `max_k`, `linear` (`plateau_r2 > 0.999`),
`n_inputs` (K), `n_outputs` (M).

!!! warning
    `outputs` is not flattened: `M = Y.shape[1]`, so pass a 2-D array (the
    `ipc.npz` layout). The $R^2(k)$ curve uses the first `k` channels in stored
    order; it is not a best-subset search.

### `report`

```python
report(res) -> str
```

`K→M` and verdict; PR, d99 and the quadratic ceiling $k(k+1)/2+k$ printed for
reference; $R^2(k)$ list; plateau.

## Recorded results

Cached `n7_field.npz`: `01_2D_director` field PR 3.87, d99 4, plateau 1.0;
intensity PR 5.72, d99 9, plateau 0.0043. `02_2D_Q_tensor` field 3.69 / 4 / 1.0,
intensity 4.21 / 10 / 0.0094. `06_nonlinearNN` (real state) PR 2.91, plateau 0.9963.
