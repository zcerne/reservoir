# `n6_dambre`

`characterization/n6_dambre.py` — **NONLINEARITY method F**, Dambre's
information processing capacity (IPC). Build a complete orthonormal family of
polynomial functions of the input (products of normalized Legendre polynomials
of the input channels, Dambre's delayed-input products with the delay axis
collapsed, since this reservoir is single-shot and spatial) and measure how
much of each the reservoir state can **linearly** reconstruct. The degree
spectrum gives the order of the nonlinearity; the total is bounded by the
number of independent readout channels.

Dataset: `ipc.npz` from [`generate_ipc_data.py`](../data_gen/generate_ipc_data.md),
inputs **i.i.d. Uniform[−1, 1] per channel** (the Legendre family is
orthonormal only for that measure). Used by
[`Validator.dambre`](class_reservoir_validator.md#dambre) (after PCA reduction,
`max_degree=3`) and [`campaign_report`](../scripts/campaign_report.md) (raw).
Plot: [`plot_function_n6_dambre_ipc`](../plotting/plot_function_n6_dambre_ipc.md).
A separate out-of-sample variant is [`scripts/ipc_dambre.py`](../scripts/ipc_dambre.md).
Formulas: [Theory](../../theory/characterization.md#n6-information-processing-capacity-dambre).

## Functions

### `dambre_ipc`

```python
dambre_ipc(data, max_degree=3, threshold=None, ridge=0.0, max_features=None) -> dict
```

| name | type | default | meaning |
|---|---|---|---|
| `data` | dict | — | `inputs` `(M, K)` (real part taken), `outputs` `(M, ...)` reservoir state, flattened to `(M, F)` |
| `max_degree` | int | `3` | highest total degree $\sum_k d_k$ of the targets |
| `threshold` | float or `None` | `None` | capacities `≤` this are set to 0. Default $2F_\text{eff}/M$ with $F_\text{eff}=2F$ for complex state, $F$ for real |
| `ridge` | float | `0.0` | Tikhonov λ of the readout: `solve(AᴴA + λI, Aᴴ)` instead of `pinv(A)` |
| `max_features` | int or `None` | `None` | cap on output channels used; columns are sub-sampled **evenly** (`linspace`). Default cap `max(8, M // 10)`. Pass the full count to opt out (the Validator passes the PCA-reduced count) |

**Algorithm.**

1. Readout design $A=[X_f, \mathbf 1]$ (`(M, F+1)`) and its pseudo-inverse.
2. For every multi-index $d=(d_1..d_K)$, $0\le d_k\le D$, $1\le\sum d_k\le D$:
   target $y_d(u)=\prod_k\tilde P_{d_k}(u_k)$, $\tilde P_n=\sqrt{2n+1}\,P_n$.
3. Capacity $C[y]=\lVert A A^{+}(y-\bar y)\rVert^2/\lVert y-\bar y\rVert^2$ — the
   **in-sample** $R^2$ of the projection; set to 0 when not above the threshold.
4. Sum per total degree.

The number of targets is $\sum_{d=1}^{D}\binom{d+K-1}{K-1}$: 34 for $K=4$,
$D=3$; 125 for $D=5$.

**Returns:**

| key | meaning |
|---|---|
| `ipc_total` | $\sum_d$ `ipc_by_degree[d]` |
| `ipc_by_degree` | `{d: Σ capacity}` |
| `targets_by_degree` | `{d: number of targets}` (the per-degree maximum) |
| `nonlinear_fraction` | degree ≥ 2 share of the total |
| `max_degree_present` | highest degree with capacity > 1e-9 |
| `bound` | `matrix_rank(X_f)`, reported as the capacity ceiling |
| `n_targets`, `n`, `f_out`, `f_used`, `threshold` | bookkeeping (`f_out` channels available, `f_used` analysed) |
| `linear` | degree ≥ 2 capacity < 1e-6 |

!!! warning "Gotchas"
    - **Too many channels** ($F\gtrsim M$): every target is fitted perfectly in-sample, the floor $2F/M$ exceeds 1 and the whole spectrum is zeroed. The default cap exists for that reason (commit `fdd6921`).
    - **Even sub-sampling** is right for spatial detectors, wrong for PCA scores (variance-ordered). That is why the Validator reduces first and passes `max_features`.
    - **Complex state** counts as two real regressors in the floor (commit `bab8e45`); a dye-free linear design otherwise showed in-sample degree-3 capacity 5.4 with held-out $R^2$ 0.
    - `bound` is the complex rank of `X_f`. For complex state the projection works in a real space of up to $2\cdot$rank dimensions, so totals can exceed `bound` (inference from the code; the 04_LC_4src field figure below shows 23.4 against a dashed "rank 24" line).
    - Totals are only comparable at the same channel count **and** `max_degree` (see [User guide](../../user-guide/characterization.md#pitfalls)).

### `report`

```python
report(res) -> str
```

Probe, output and target counts and the threshold; total with `bound`;
capacity by degree; nonlinear fraction and highest degree; verdict.

## Internal helpers

| name | what it does |
|---|---|
| `_legendre_norm(u, n)` | $\sqrt{2n+1}\,P_n(u)$ via `numpy.polynomial.legendre.legval`; unit second moment under Uniform[−1, 1] |

## Example

```python
from n6_dambre import dambre_ipc, report
res = dambre_ipc({"inputs": U, "outputs": state}, max_degree=3)
print(report(res))
```

## Recorded results

`04_LC_4src`, Validator, 4 inputs, degree ≤ 3 (cached figures): field view
degree 1 4.00 (100 %), degree 2 0.00, degree 3 19.43 (97 %), total 23.43;
intensity view degree 1 0.00, degree 2 10.00 (100 %), degree 3 0.92. The
field is odd, the intensity even.

![n6 field IPC, 04_LC_4src](../../theory/img/char_n6_04_LC_4src_field.png)

Design 17 (802 intensity outputs, 400 probes): the stock in-sample threshold
$2F/M=4.01>1$ zeroed everything; with an out-of-sample 300/100 split and a
shuffle control: degree 1 0.02 (= floor), degree 2 10.00/10, degree 3 0.10
(`RC - Chat Notes`, 2026-07-13/14).
