# `analysis_T/save_T_prediction.py`

Precomputes and saves the T-matrix prediction for the source amplitude currently in the design JSON.

```bash
python analysis_T/save_T_prediction.py <design>        # default data/test2D
```

## Inputs

- `<design>/simulation_data.json`: `amplitude` of the first `class: "source"` object (a scalar is wrapped in a list).
- `<design>/simulation_T/T_matrix.npz`: `T_Ey`, `T_Ex`, `T_Ez`.

## Output

`<design>/simulation_T/T_prediction.npz`:

| key | meaning |
|---|---|
| `amplitude` | the amplitude vector $a$ |
| `E_Ey`, `E_Ex`, `E_Ez` | $T_c\,a$, complex, length $N_y$ |
| `I_out` | $\sum_c \lvert E_c\rvert^2$ |

Prints the amplitude and max/sum of `I_out`. No `run_until` normalisation is applied.
