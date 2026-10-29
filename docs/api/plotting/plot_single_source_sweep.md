# `plotting/plot_single_source_sweep.py`

Figure for the dataset written by [`single_source_sweep.py`](../root/single_source_sweep.md): an input/output amplitude sweep in which every source strip is driven at the same amplitude `level`. A linear device gives ‖out‖ ∝ level (slope 1 on log–log) and a flat gain; any bend is the device's own amplitude dependence (saturation if the gain falls, threshold-like build-up if it rises).

Called by [`PlotMain`](plot_main.md), which loads `datasets/single_source_sweep.npz` and `datasets/single_source_sweep_meep.npz` (the same sweep through MEEP) directly, because they are not validator results. No command line.

![Single-source sweep](img/single_source_sweep_05.png)

*Example output: `single_source_sweep_sweep.png` of `data/final_reservoir_comparison/05_adding_mirror` (2026-08-03).*

## Functions

### `plot_single_source_amplitude_sweep`

```python
plot_single_source_amplitude_sweep(res: dict, fig_dir: str | Path,
                                   suffix: str = "") -> Path
```

| name | type | default | meaning |
|---|---|---|---|
| `res` | `dict` | **required** | the sweep npz as a dict |
| `fig_dir` | `str | Path` | **required** | output directory (created) |
| `suffix` | `str` | `""` | appended to the file name |

Panels:

- **left:** ‖out‖ against drive on log–log, with the slope-1 line anchored at the weakest level;
- **right:** gain as % of the small-signal gain (the gain at the weakest level), each point labelled.

The verdict in the title is `LINEAR` if the gain never moves by 1 % or more, else `NONLINEAR (max X% gain change)`.

**Returns and writes** `<fig_dir>/single_source_sweep<suffix>.png` (140 dpi). `PlotMain` uses the tags `_sweep` and `_sweep_meep`.

## Internal helpers

| helper | what it does |
|---|---|
| `_sweep_arrays(res)` | `(drive, ‖out‖, gain)` sorted by drive, from `levels`/`out_norm` or the aliases `E_in`/`E_out`; `gain` is read if stored, else `‖out‖/drive`. Raises `KeyError` if neither key pair exists |

## Gotchas

- The small-signal reference is the **lowest** drive in the file. If that point is already compressed, the whole gain curve reads as "linear" relative to it.
- The figure function has no docstring; the module docstring describes it.
