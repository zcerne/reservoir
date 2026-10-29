# `data_gen/generate_superposition_data.py`

Probe set for the **superposition test** (nonlinearity method A, `n1_superposition.super_position_test`): compare $f(\alpha E_1 + \beta E_2)$ with $\alpha f(E_1) + \beta f(E_2)$.

Work items (deterministic from `--seed`):

| items | run |
|---|---|
| `0 .. n_base-1` | base input `E_base[i]` |
| `n_base .. n_base+n_trials-1` | combination `α·E_base[i] + β·E_base[j]` for a random pair `i ≠ j` |

Each base is run once and reused by every trial that references it. Amplitudes are real.

## CLI

| flag | type | default | meaning |
|---|---|---|---|
| `--path` | str | required | design folder |
| `--out` | str | `<path>/datasets/superposition.npz` | assembled dataset |
| `--n_base` | int | `8` | base pool size |
| `--n_trials` | int | `40` | number of combinations |
| `--scale` | float | `1.0` | base amplitude scale |

plus [extras flags](gen_common.md#add_extras_args) and [common flags](gen_common.md#add_common_args).

## Functions

### `_plan`

```python
_plan(seed, n_base, n_trials, n_strips, scale) -> (E_base, combos)
```

`E_base = rng.normal(size=(n_base, n_strips)) * scale`. Each combo is `(i, j, a, b)` with `i, j = rng.choice(n_base, 2, replace=False)`, `a = rng.normal() * (scale / max(scale, 1))`, `b = rng.normal()`.

!!! note
    For `scale ≥ 1` the factor on `a` is 1; for `scale < 1`, `a` is multiplied by `scale` while `b` is not. The two coefficients are then drawn from different distributions. The code does not explain this choice.

### `main`

Builds the plan (except for `--count`/`--assemble`), defines `run_one`/`assemble`, and calls [`run_mode`](gen_common.md#run_mode).

## Output

Parts: base parts `kind="base"`, `output`, `inp`; combo parts `kind="combo"`, `output`, `i`, `j`, `alpha`, `beta`; extras on both.

| key | shape | meaning |
|---|---|---|
| `E1`, `E2` | (T, n_strips) | the two base inputs of each trial |
| `alpha`, `beta` | (T,) | coefficients |
| `out1`, `out2` | (T, F) complex | outputs of the two bases |
| `out_combo` | (T, F) complex | output of the combination |
| `components`, `out_sensor` | | as in the other generators |
| extras | | collected from the **combo** parts only |

## Example

```bash
python data_gen/generate_superposition_data.py --path data/reservoir_clasifications/01_2D_director \
    --n_base 8 --n_trials 40
```

Recorded: for the 13_2D_sted design the superposition test gave $R^2 = 1.0000$ (linear) at drives ≤ 10 (memory note `project_sted_reservoir_linear_gain_unsaturated`).
