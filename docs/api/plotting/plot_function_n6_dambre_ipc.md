# `plotting/plot_function_n6_dambre_ipc.py`

Figure for the result of [`n6_dambre.dambre_ipc()`](../characterization/n6_dambre.md#dambre_ipc), Method F: Information Processing Capacity (IPC) by polynomial degree, against the reachable ceiling ([theory](../../theory/characterization.md#n6-information-processing-capacity-dambre)). Called by [`PlotMain`](plot_main.md) (`n6`, `n6_field`, `n6_intensity`) and by [`plot_ipc_by_drive`](plot_ipc_by_drive.md) and [`nn_ipc_1000`](nn_ipc_1000.md). No command line.

![n6 figure](img/n6_dambre_ipc_nn1000_field.png)

*Example output: `n6_dambre_ipc_nn1000_field.png`, the random-sigmoid reference NN (written by [`nn_ipc_1000`](nn_ipc_1000.md), 2026-08-07).*

## Functions

### `plot_n6_dambre_ipc`

```python
plot_n6_dambre_ipc(res: dict, fig_dir: str | Path, suffix: str = "") -> Path
```

Bar per target degree (degree 1 in C0, the rest in C1), each labelled with its capacity and, when `targets_by_degree` is present, the percentage of the targets of that degree. A dashed line marks the ceiling.

| name | type | default | meaning |
|---|---|---|---|
| `res` | `dict` | **required** | `dambre_ipc` result |
| `fig_dir` | `str | Path` | **required** | output directory (created) |
| `suffix` | `str` | `""` | appended to the file name |

Keys read from `res`:

| key | use |
|---|---|
| `ipc_by_degree` | bar heights |
| `bound` | rank(X), the capacity ceiling |
| `n_targets` (optional) | number of target functions; the ceiling becomes `min(bound, n_targets)` |
| `targets_by_degree` (optional) | per-degree target count, for the % labels |
| `ipc_total`, `nonlinear_fraction`, `linear` | title |
| `f_used`, `f_out` (optional) | title shows `f_used/f_out ch` when they differ |

The ceiling is `min(rank, n_targets)`: with K inputs and a low maximum degree there are fewer targets than readout channels, and drawing the rank alone would squash every real bar against the axis. The y range is `[0, 1.12 · ceiling]`.

**Returns and writes** `<fig_dir>/n6_dambre_ipc<suffix>.png` (140 dpi).

!!! note
    Comparing totals between figures is meaningful only at the same channel count and the same `max_degree`. `Validator.dambre` uses `max_degree=3`; [`plot_ipc_by_drive`](plot_ipc_by_drive.md) defaults to 5. See [figures guide](../../user-guide/figures.md#ipc-figures).
