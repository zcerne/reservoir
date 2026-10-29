# `plotting/plot_function_n3_amplitude_dependance.py`

Figure for the result of `characterization/n3_amplitude_dependant.py` (`amplitude_dependance()`), Method C. The best linear approximation (BLA) G of a linear system does not depend on the drive level, so any drift of G with level is nonlinearity, and the level where the drift turns on says where (Pintelon–Schoukens style). Called by [`PlotMain`](plot_main.md) for `n3_field` and `n3_intensity`. No command line.

See [n3_amplitude_dependant](../characterization/n3_amplitude_dependant.md).

## Functions

### `plot_n3_amplitude_dependance`

```python
plot_n3_amplitude_dependance(res: dict, fig_dir: str | Path, suffix: str = "") -> Path
```

Log–log plot against drive level of the relative drift ‖G_l − G_ref‖/‖G_ref‖ (circles) and the singular-value drift (squares), with the threshold 1e-6 and a grey vertical line at the reference level.

| name | type | default | meaning |
|---|---|---|---|
| `res` | `dict` | **required** | n3 result dict |
| `fig_dir` | `str | Path` | **required** | output directory (created) |
| `suffix` | `str` | `""` | appended to the file name |

Keys read from `res`: `levels`, `drift`, `sv_drift`, `ref_level`, `linear`.

**Returns and writes** `<fig_dir>/n3_amplitude_dependance<suffix>.png` (140 dpi).

!!! note
    Both axes are logarithmic. A drift of exactly 0 (the reference level itself) is not drawn.
