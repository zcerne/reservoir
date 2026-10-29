# `plotting/plot_function_n2_linear_residual.py`

Figure for the result of `characterization/n2_linear_residual.py` (`linear_residual()`), Method B: how much output variance no linear map of the input explains. Called by [`PlotMain`](plot_main.md) for the keys `n2`, `n2_field` and `n2_intensity`. No command line.

See [n2_linear_residual](../characterization/n2_linear_residual.md) for the method.

## Functions

### `plot_n2_linear_residual`

```python
plot_n2_linear_residual(res: dict, fig_dir: str | Path, suffix: str = "") -> Path
```

One bar (the mean held-out 1 − R² with its standard deviation as the error bar), the individual train/test splits as dots around it, and the linear threshold 1e-6. Log y axis.

| name | type | default | meaning |
|---|---|---|---|
| `res` | `dict` | **required** | n2 result dict |
| `fig_dir` | `str | Path` | **required** | output directory (created) |
| `suffix` | `str` | `""` | appended to the file name |

Keys read from `res`: `per_repeat` (dots), `residual_fraction` (bar), `residual_std` (error bar), `linear`, `underdetermined` (adds "(underdetermined)" to the title), `n`, `f_in`, `f_out`.

**Returns and writes** `<fig_dir>/n2_linear_residual<suffix>.png` (140 dpi).
