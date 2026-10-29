# `n1_superposition`

`characterization/n1_superposition.py` — **NONLINEARITY method A**, the
superposition test: the definition of linearity checked directly. For each
trial the reservoir is forward-run on two base inputs $E_1$, $E_2$ **and** on
the combination $\alpha E_1+\beta E_2$; the measured combined output is
compared with the computed prediction $\alpha f(E_1)+\beta f(E_2)$. No model
is fitted.

Dataset: `superposition.npz` from
[`generate_superposition_data.py`](../data_gen/generate_superposition_data.md)
(three forward runs per trial). Used by
[`Validator.superposition`](class_reservoir_validator.md#superposition) and
[`campaign_report`](../scripts/campaign_report.md). Formula:
[Theory](../../theory/characterization.md#n1-superposition-test).

## Functions

### `super_position_test`

```python
super_position_test(data) -> dict
```

| key in `data` | shape | meaning |
|---|---|---|
| `alpha`, `beta` | `(T,)` complex | mixing scalars |
| `out1`, `out2` | `(T, ...)` | outputs $f(E_1)$, $f(E_2)$ |
| `out_combo` | `(T, ...)` | output $f(\alpha E_1+\beta E_2)$ |
| `E1`, `E2` | `(T, n_in)`, optional | base inputs, provenance only |

Outputs are flattened after axis 0; fields or intensities both work.
Raises `ValueError` if the trial counts differ.

Per trial
$v_t=\lVert y_c-(\alpha y_1+\beta y_2)\rVert/\lVert y_c\rVert$ (with
`1e-30` added to the denominator).

**Returns:** `violation` (mean $v_t$), `violation_std`, `violation_max`,
`per_trial` (array), `r2` $=1-\overline{v^2}$, `n_trials`, `linear`
(`violation < 1e-6`).

!!! note
    An affine map ($f(x)=Gx+b$) fails this test: the prediction
    $\alpha f(E_1)+\beta f(E_2)$ carries $(\alpha+\beta)b$ instead of $b$. The
    cached `05_linearNN` (identity activation, with bias) shows violation
    0.447, $R^2$ 0.686.

### `report`

```python
report(res) -> str
```

Three lines: trial count; mean/std/max violation; $R^2$ and the
`LINEAR`/`NONLINEAR` verdict at threshold 1e-6.

## Recorded results

Cached `01_2D_director/stats_data/n1.npz`: field violation 0.0 ($R^2$ 1.0),
intensity violation 1.786 ($R^2$ −7.02). `06_nonlinearNN`: 1.188 ($R^2$ −1.04).
