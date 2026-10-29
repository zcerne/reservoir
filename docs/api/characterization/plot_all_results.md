# `plot_all_results`

`characterization/plot_all_results.py` — one combined figure of the early
(June 2026) characterization results over three linear operators: an identity
(100 × 100), the single-pass 2D LC reservoir (`test2D`) and the MNIST reservoir
(`source_mnist`), each read out three ways: field, $|E|^2$ and a sigmoid.

!!! warning "Needs stored T-matrices"
    The stale `c_covariance_PCA` import was renamed to
    [`m2_covariance_PCA`](m2_covariance_PCA.md) in commit `95fc2db`. The
    script still needs `<RES>/source_mnist/simulation_T/T_matrix.npz`
    (`ops["MNIST"]` raises `KeyError` without it); new T-matrices cannot be
    built on this branch.

## Command line

```bash
python characterization/plot_all_results.py
```

No flags. `RES = ~/Orion/resevoir/data`. Inputs:
`<RES>/{test2D,source_mnist}/simulation_T/T_matrix.npz` (key `T_Ey`).
Output: `<RES>/reservoir_all_results.png` (2 × 2 panels):

1. SVD spectrum of the field map ([`best_linear_approx`](m1_best_linear_approx.md)`["power"]`) per operator;
2. PCA explained-variance spectrum of $|E|^2$ with the expansion ratio in the legend;
3. expansion ratio bar chart, operator × readout;
4. MNIST + sigmoid at gains 0.3, 1, 3, 8, 20 vs the $|E|^2$ expansion.

Probes: `3 N + 40` random complex inputs per operator (`N` = input count), one
global `default_rng(0)`.

## Functions

| function | signature | what it does |
|---|---|---|
| `sig` | `sig(x)` | logistic $1/(1+e^{-x})$ |
| `load_ops` | `load_ops() -> dict` | `{"identity": eye(100)}` plus any of the two T-matrices that exist |
| `readouts` | `readouts(G, Ein) -> dict` | the three readouts of $E=GE_\text{in}$ (below) |
| `main` | `main() -> int` | builds the figure, saves it, returns 0 |

`readouts` returns the keys `"field"` ($E$), `"|E|^2"` ($\lvert E\rvert^2$
cast to complex) and `"sigmoid"`
($\sigma(\mathrm{Re}\,E/s)+i\,\sigma(\mathrm{Im}\,E/s)$, $s$ the standard
deviation of $\mathrm{Re}\,E$).

## Recorded output

The cached figure (`data/reservoir_all_results.png`, 2026-06-26, made before the
module rename):

![all results](img/reservoir_all_results.png)
