# `plotting/plot_function_n1_superposition.py`

Figure for the result of `characterization/n1_superposition.py` (`super_position_test()`), Method A of the [characterization suite](../characterization/n1_superposition.md). Called by [`PlotMain`](plot_main.md) for the result keys `n1_field` and `n1_intensity`. No command line.

## Functions

### `plot_n1_superposition`

```python
plot_n1_superposition(res: dict, fig_dir: str | Path, suffix: str = "") -> Path
```

Histogram of the per-trial superposition violation ‖out_combo − (α·out1 + β·out2)‖ / ‖out_combo‖ on a log10 axis, with the mean (crimson dashed) and the linear threshold 1e-6 (black dotted).

| name | type | default | meaning |
|---|---|---|---|
| `res` | `dict` | **required** | n1 result dict |
| `fig_dir` | `str | Path` | **required** | output directory (created) |
| `suffix` | `str` | `""` | appended to the file name |

Keys read from `res`:

| key | use |
|---|---|
| `per_trial` | per-trial violations (histogram); `min(30, max(5, size // 2))` bins |
| `violation` | mean violation (vertical line, legend) |
| `linear` | verdict LINEAR / NONLINEAR in the title |
| `n_trials` | title |
| `r2` | title |

**Returns and writes** `<fig_dir>/n1_superposition<suffix>.png` (140 dpi). `PlotMain` passes `suffix=f"{suffix}_n1_field"` etc., giving e.g. `n1_superposition_n1_field.png`.

!!! note
    The 1e-6 threshold line is drawn by the plot itself; it is not read from `res`. If the characterization module uses a different threshold, the line and the verdict in the title can disagree.
