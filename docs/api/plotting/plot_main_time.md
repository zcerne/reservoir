# `plotting/plot_main_time.py`

Single entry point for the **time-domain** figures: the `plot_main.py` of the memory designs. The n1–n7 methods reduce a run to scalars; for the memory designs the time axis is the measurement (is an input symbol still legible in the output some symbols later?). This driver plots what happened during the run:

| figure | plotter | when |
|---|---|---|
| input vs output over time | [`plot_output_over_time`](plot_output_over_time.md) | always, if a `point_snap.npz` exists |
| dye populations vs time, population snapshots | [`plot_population_timeseries`, `plot_population_snapshots`](plot_populations.md) | runs with a pump (a source with `source_type: "continuous"`) |
| \|E\|² snapshot grids | [`plot_field_snapshots`](plot_field_snapshots.md) | every JSON object whose `sensor_type` contains `snap` |

## Command line

```text
python plotting/plot_main_time.py --path PATH [--all] [--fig-dir FIG_DIR]
       [--component COMPONENT] [--t-max T_MAX]
```

| flag | default | meaning |
|---|---|---|
| `--path` | **required** | design directory, or a group directory with `--all` |
| `--all` | off | treat `--path` as a group and plot every design directly under it |
| `--fig-dir` | `<design>/figures` | output directory (shared by all designs if given with `--all`) |
| `--component` | `Ey` | stored polarization to plot |
| `--t-max` | `None` | truncate the time axis (output-over-time figure only) |

**Inputs:** `<design>/simulation_data.json`; `point_snap.npz`, `pop_monitor.npz` and the snapshot monitors' npz, from the local design or a mirror.
**Outputs:** `output_over_time.png`, `pop_timeseries.png`, `pop_snapshots_N3.png`, `field_snapshots_<monitor>_<component>.png` in the figure directory.

```bash
python plotting/plot_main_time.py --path data/memory_testing/mem_R0.5_p150_s0
python plotting/plot_main_time.py --path data/memory_testing --all
```

## Classes

### `PlotMainTime`

```python
PlotMainTime(design_path: str, fig_dir: str | None = None,
             component: str = "Ey", t_max: float | None = None)
```

| name | type | default | meaning |
|---|---|---|---|
| `design_path` | `str` | **required** | design directory |
| `fig_dir` | `str | None` | `None` | output directory; `None` means `<design>/figures` |
| `component` | `str` | `"Ey"` | component for the output trace and the snapshot grids |
| `t_max` | `float | None` | `None` | passed to `plot_output_over_time` only |

Attributes: `path` (`Path`), `fig_dir` (`Path`), `component`, `t_max`, `saved`.

#### `run`

```python
pmt.run() -> list[Path]
```

Creates `fig_dir`, locates the data with `_data_dir()`, then calls the plotters through `_try`. Returns the written paths. If no `point_snap.npz` is found anywhere, nothing is plotted and `[]` is returned.

## Functions

### `design_dirs`

```python
design_dirs(root: str | Path) -> list[Path]
```

`[root]` if `root/simulation_data.json` exists; otherwise every direct subdirectory that has one, sorted.

## Internal helpers

| helper | what it does |
|---|---|
| `_data_dir()` | the backend output dir that holds the run (local or a mirror): `find_snapshot(path).parent`, or `None` |
| `_cfg()` | `simulation_data.json` as a dict |
| `_try(label, fn, *args, **kw)` | runs one plot; `FileNotFoundError` → "no data — skipped", any other exception → "FAILED", `None` result → "nothing to plot — skipped"; a path is appended to `saved` |

## Gotchas

!!! note "Population and snapshot figures before commit `e4b5a0f`"
    `_data_dir()` used to return the design root, which the population and snapshot plotters took as the backend directory; they found no `pop_monitor.npz` and were reported as "no data — skipped". It now returns the backend directory, and `data ← <dir>` is printed only for a mirror.

- `--component` (default `Ey`) is also passed to the snapshot grids, which then show \|Ey\|² only, not the total \|E\|².
- `has_pump` is true for any source with `source_type: "continuous"`. Pulsed-pump designs get no population figures.
- `--t-max` does not limit the population or snapshot figures.
