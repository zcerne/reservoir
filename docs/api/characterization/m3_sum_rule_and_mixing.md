# `m3_sum_rule_and_mixing`

`characterization/m3_sum_rule_and_mixing.py` — **MODES methods D and E**:
the sum rule (total coupling strength, no SVD needed) and the mixing
diagnostic (does the operator scramble its inputs or pass them straight
through?). The identity has a full mode count and zero mixing, so channel
counts from [`m1`](m1_best_linear_approx.md) mean little without this check.

Both act on the coupling operator `G` from
[`best_linear_approx`](m1_best_linear_approx.md#best_linear_approx). Used by
[`Validator.modes`](class_reservoir_validator.md#modes). Formulas:
[Theory](../../theory/characterization.md#m3-sum-rule-and-mixing).

## Functions

### `sum_rule`

```python
sum_rule(G) -> dict
```

| name | type | meaning |
|---|---|---|
| `G` | complex `(f_out, f_in)` | coupling operator |

Returns `sum_rule` $S=\sum_{ij}\lvert G_{ij}\rvert^2$ (equal to
$\sum_j s_j^2$), `frobenius` $\sqrt S$, `f_out`, `f_in`, `shape`. A linear
(field) quantity: compute it on the field operator, before any $|E|^2$.

### `mixing`

```python
mixing(G, s=None, Vh=None, hi_frac=0.5) -> dict
```

| name | type | default | meaning |
|---|---|---|---|
| `G` | complex `(f_out, f_in)` | — | coupling operator |
| `s` | array or `None` | `None` | singular values from `m1`; recomputed with `Vh` if either is `None` |
| `Vh` | array or `None` | `None` | right singular vectors `(k, f_in)` |
| `hi_frac` | float | `0.5` | fraction of the strongest channels to average over; `n_hi = max(1, round(hi_frac * k))` |

**Returns:**

| key | meaning |
|---|---|
| `offdiag_frac` | $1-\sum_i\lvert G_{ii}\rvert^2/\sum_{ij}\lvert G_{ij}\rvert^2$ for square `G`; `None` otherwise |
| `delocalization` | mean of $(\mathrm{IPR}_j-1)/(N-1)$ over the `n_hi` strongest input modes, in $[0,1]$ |
| `ipr` | mean $\mathrm{IPR}_j = 1/\sum_i p_{ij}^2$, $p_{ij}=\lvert V_{ji}\rvert^2/\sum_i\lvert V_{ji}\rvert^2$ (number of basis elements spanned) |
| `per_mode_deloc` | per-mode normalized delocalization |
| `n_hi` | number of channels averaged |

!!! warning
    - For the usual rectangular far-field operator (`f_out` ≫ `f_in`) `offdiag_frac` is `None`; only the delocalization is reported (cached values below show `None`).
    - With `f_in == 1` the normalization divides by `N - 1 = 0`.
    - The delocalization is measured in the **input** basis (`Vh`), which for 4 strips has only 4 elements.

### `report`

```python
report(res_sum=None, res_mix=None) -> str
```

Prints the sum rule and Frobenius norm, the operator shape, the off-diagonal
fraction (`n/a (non-square)` when `None`) and the delocalization with its IPR.
Either argument may be `None`.

## Example

```python
from m1_best_linear_approx import best_linear_approx
from m3_sum_rule_and_mixing import sum_rule, mixing, report
bla = best_linear_approx({"inputs": X, "outputs": Y})
print(report(sum_rule(bla["G"]), mixing(bla["G"], s=bla["s"], Vh=bla["Vh"])))
```

## Recorded results

Cached `stats_data/modes.npz`: `m3_mix.delocalization` 0.338 (`01_2D_director`),
0.400 (`02_2D_Q_tensor`), 0.517 (`05_linearNN`), 0.324 (`06_nonlinearNN`);
`offdiag_frac` is `None` for all four (non-square `G`).
