# `plotting/plot_function_n5_volterra_series.py`

Figure for the result of `characterization/n5_voltera_series.py` (`volterra_series()`), Method E: the Volterra kernel-energy breakdown. Called by [`PlotMain`](plot_main.md) for `n5`, `n5_field` and `n5_intensity`. No command line.

See [n5_voltera_series](../characterization/n5_voltera_series.md).

## Functions

### `plot_n5_volterra_series`

```python
plot_n5_volterra_series(res: dict, fig_dir: str | Path, suffix: str = "") -> Path
```

Two panels:

- **left:** held-out R² against the maximum polynomial degree included (cumulative fit quality);
- **right:** the incremental R² gain attributed to each order; order 1 in C0, higher orders in C1.

| name | type | default | meaning |
|---|---|---|---|
| `res` | `dict` | **required** | n5 result dict |
| `fig_dir` | `str | Path` | **required** | output directory (created) |
| `suffix` | `str` | `""` | appended to the file name |

Keys read from `res`: `r2_by_maxdeg` (dict degree → R²), `gain_by_order` (dict order → gain), `max_order`, `degree`, `n`, `linear_fraction`, `nonlinear_fraction`, `linear`.

The left y axis runs from `min(0, min R²) − 0.05` to 1.05.

**Returns and writes** `<fig_dir>/n5_volterra_series<suffix>.png` (140 dpi).
