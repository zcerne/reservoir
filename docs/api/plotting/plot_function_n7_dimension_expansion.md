# `plotting/plot_function_n7_dimension_expansion.py`

Figure for the result of `characterization/n7_dimention_expansion.py` (`dimension_expansion()`), Method G. A linear map keeps the output about K-dimensional (K inputs); \|E\|² inflates it. Called by [`PlotMain`](plot_main.md) for `n7`, `n7_field` and `n7_intensity`. No command line.

See [n7_dimention_expansion](../characterization/n7_dimention_expansion.md).

## Functions

### `plot_n7_dimension_expansion`

```python
plot_n7_dimension_expansion(res: dict, fig_dir: str | Path, suffix: str = "") -> Path
```

Two panels:

- **left:** cumulative PCA explained variance of the output against the number of components, with the 99 % line labelled by `d99`;
- **right:** held-out R² of the best linear fit against the number k of input channels used.

| name | type | default | meaning |
|---|---|---|---|
| `res` | `dict` | **required** | n7 result dict |
| `fig_dir` | `str | Path` | **required** | output directory (created) |
| `suffix` | `str` | `""` | appended to the file name |

Keys read from `res`: `cum_explained`, `d99`, `pr` (participation ratio, left title), `r2_vs_k` (dict k → R²), `plateau_r2`, `max_k`, `n_inputs`, `n_outputs`, `linear`.

**Returns and writes** `<fig_dir>/n7_dimension_expansion<suffix>.png` (140 dpi).
