# `plotting/plot_populations.py`

Dye-level population plots from a population monitor (`pop_monitor.npz`), plus the snapshot-grid and file-lookup helpers that the other time-domain plotters import.

Imported by [`plot_field_snapshots`](plot_field_snapshots.md), [`animate_field_snapshots`](animate_field_snapshots.md), [`plot_simulation`](plot_simulation.md) and [`plot_main_time`](plot_main_time.md). The import is a plain `from plot_populations import ...`, so `plotting/` must be on `sys.path`. Running a script from `plotting/` or as `python plotting/<script>.py` does that.

**Two npz formats are accepted:**

| format | keys | `N` shape |
|---|---|---|
| new (SimpleSim) | `t`, `N`, `levels`, optional `snap_t`, `snap_N`, `x`, `y` | `(n_steps, n_levels)`, already summed over space |
| old (legacy) | `times`, `N`, `levels`, `x`, `y`, `snap_interval` | `(n_snaps, 4, nx, ny)`, full spatial |

`levels` defaults to `["N1", "N2", "N3", "N4"]` when the key is missing.

## Command line

```text
python plotting/plot_populations.py design_path [--n N] [--level LEVEL]
                                   [--snap-t1 T1] [--snap-t2 T2] [--suffix SUFFIX]
```

| flag | default | meaning |
|---|---|---|
| `design_path` | **required** | design folder (holds `simulation_gpumeep/`) |
| `--n` | `3` | snapshot grid size (n×n) |
| `--level` | `2` | dye level for the snapshots, 0-based (`2` = N3) |
| `--snap-t1` | `None` | snapshot window start |
| `--snap-t2` | `None` | snapshot window end |
| `--suffix` | `""` | run suffix (`pop_monitor_<suffix>.npz`) |

**Input:** `<design>/<backend dir>/pop_monitor[_<suffix>].npz`, with the backend directory chosen by [`sim_dir`](#sim_dir).
**Output:** `<design>/figures/pop_snapshots_<level name><suffix>.png` and `<design>/figures/pop_timeseries<suffix>.png`.

```bash
python plotting/plot_populations.py data/lasing_testing/01_basic_test --n 3 --level 2
```

![Population time series](img/pop_timeseries_01_basic_test.png)

*Example output: `pop_timeseries.png` of `data/lasing_testing/01_basic_test` (2026-07-28).*

## Public functions

### `sim_dir`

```python
sim_dir(design_path: str | Path) -> str
```

Returns the backend output directory of a design. The candidates are tried in the order `simulation_gpumeep`, `simulation_meep`, `simulation`. The first one that exists and holds at least one `.npz` wins. If none holds an npz, the first one that exists is returned. If none exists, `<design>/simulation_gpumeep` is returned anyway.

The plain `simulation/` directory comes last because it holds the LC fields cache and the legacy (pre-backend) layout.

!!! note
    Only one backend can be picked. To plot a second backend of the same design, pass `data_dir` to the functions below.

### `sensor_npz`

```python
sensor_npz(design_path: str | Path, key: str, suffix: str = "",
           data_dir: str | Path | None = None) -> str
```

Path of sensor `key`'s npz. Mirrors SimpleSim's `sim_data.tagged()` naming.

| name | type | default | meaning |
|---|---|---|---|
| `design_path` | `str | Path` | **required** | design folder |
| `key` | `str` | **required** | sensor name, e.g. `"pop_monitor"`, `"snapshot_1"` |
| `suffix` | `str` | `""` | run suffix; leading/trailing `_` are stripped |
| `data_dir` | `str | Path | None` | `None` | backend directory; `None` uses [`sim_dir`](#sim_dir) |

Resolution order:

1. `<dir>/<key>_<suffix>.npz` (or `<dir>/<key>.npz` with no suffix), if it exists;
2. the legacy spelling `<dir>/<key>_<suffix>.npz` with the suffix *not* stripped, which with an empty suffix is `<key>_.npz`, if it exists;
3. otherwise the clean name from step 1, even though it does not exist. The caller's `np.load` then raises `FileNotFoundError`.

### `pick_snapshots`

```python
pick_snapshots(times: np.ndarray, n: int,
               t_range: tuple[float, float] | None) -> np.ndarray
```

Indices of up to n² snapshots inside `t_range` (either bound may be `None`, meaning the first or last time). The step is `max(1, len(idxs) // n²)` and the first n² indices at that step are kept. If fewer than n² result, the last indices of the window are added.

Raises `ValueError` if no snapshot lies inside `t_range`.

!!! note
    The picked snapshots start at the window start but need not reach its end: with 100 snapshots and n = 3 the step is 11 and the last pick is index 88.

### `grid_figure`

```python
grid_figure(maps: np.ndarray, times: np.ndarray, pick: np.ndarray,
            x: np.ndarray, y: np.ndarray, n: int, title: str,
            cbar_label: str, out: Path, cmap: str = "inferno",
            norm=None) -> Path
```

Draws the picked 2-D maps on an n×n grid (`figsize=(3n, 3n)`, constrained layout) with one shared colour bar, saves `out` at 150 dpi and returns it.

| name | type | default | meaning |
|---|---|---|---|
| `maps` | `ndarray` | **required** | `(n_snaps, nx, ny)`; indexed by the *original* snapshot index, `maps[pick[k]]` |
| `times` | `ndarray` | **required** | snapshot times, used for the panel titles `t = …` |
| `pick` | `ndarray` | **required** | indices from [`pick_snapshots`](#pick_snapshots) |
| `x`, `y` | `ndarray` | **required** | axis coordinates for `pcolormesh` |
| `n` | `int` | **required** | grid size |
| `title` | `str` | **required** | figure title |
| `cbar_label` | `str` | **required** | colour-bar label |
| `out` | `Path` | **required** | output PNG path; the parent directory is created |
| `cmap` | `str` or colormap | `"inferno"` | colour map |
| `norm` | `Normalize | None` | `None` | if `None`, a linear scale from the min to the max over the picked maps |

Each map is transposed before plotting, so rows are y and columns x. Panels have equal aspect and no ticks; unused panels are hidden.

### `plot_population_snapshots`

```python
plot_population_snapshots(design_path: str | Path, n: int = 3, level: int = 2,
                          t_range: tuple[float, float] | None = None,
                          suffix: str = "",
                          fig_dir: str | Path | None = None,
                          data_dir: str | Path | None = None) -> Path | None
```

Spatial population of one dye level on an n×n snapshot grid.

| name | type | default | meaning |
|---|---|---|---|
| `design_path` | `str | Path` | **required** | design folder |
| `n` | `int` | `3` | grid size (9 snapshots) |
| `level` | `int` | `2` | 0-based index into `levels` (`2` = N3) |
| `t_range` | `tuple | None` | `None` | `(t_min, t_max)` window |
| `suffix` | `str` | `""` | run suffix |
| `fig_dir` | `str | Path | None` | `None` | output directory; `None` means `<design>/figures` |
| `data_dir` | `str | Path | None` | `None` | backend directory, see [`sensor_npz`](#sensor_npz) |

**Returns** the PNG path, or `None` (with a printed message) if the file holds only per-level totals.
**Writes** `<fig_dir>/pop_snapshots_<level name><suffix>.png`, e.g. `pop_snapshots_N3.png`.

!!! note
    The docstring still lists an `npz_path` parameter. There is none; the file is found with `sensor_npz(design_path, "pop_monitor", suffix, data_dir)`.

### `plot_population_timeseries`

```python
plot_population_timeseries(design_dir: str | Path, suffix: str = "",
                           fig_dir: str | Path | None = None,
                           data_dir: str | Path | None = None) -> Path
```

Total population of each level against time, one line per level (colours C0 to C3). Old full-spatial files are summed over the two spatial axes.

**Writes** `<fig_dir>/pop_timeseries<suffix>.png` (150 dpi). `fig_dir` defaults to `<design_dir>/figures`.

**Raises** `FileNotFoundError` if `pop_monitor[_<suffix>].npz` is missing.

## Internal helpers

| helper | what it does |
|---|---|
| `_resolve_snapshots(d)` | `(N_spatial, t_snap, x, y, levels)` from `snap_N`/`snap_t` (new) or a 4-D `N` (old); `(None, [], [], [], levels)` if neither |
| `_resolve_timeseries(d)` | `(N_summed, t, levels)`; a 2-D `N` is returned as is, a 4-D `N` is summed over axes 2 and 3 |

## Gotchas

- The sensor name is fixed to `pop_monitor`. A population monitor with a different name is never read, also not through [`PlotSimulation`](plot_simulation.md).
- The output file name appends `suffix` unchanged and without a separator, so `suffix="v2"` gives `pop_timeseries` + `v2` = `pop_timeseriesv2.png`. Pass `"_v2"` to get `pop_timeseries_v2.png`; `sensor_npz` strips the underscore, so both spellings find the same input.
- The time axis is labelled `time` with no unit. SimpleSim times are MEEP units.
