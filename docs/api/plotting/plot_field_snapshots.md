# `plotting/plot_field_snapshots.py`

Instantaneous intensity |E|² snapshots of one monitor on an n×n grid. Shares the grid layout with the population snapshots ([`grid_figure`](plot_populations.md#grid_figure)), so both figure types look the same.

Imported by [`animate_field_snapshots`](animate_field_snapshots.md) (`_load_components`), [`plot_simulation`](plot_simulation.md) and [`plot_main_time`](plot_main_time.md).

**Two snapshot formats are read:**

| written by | keys | field shape |
|---|---|---|
| `2Dsnap` sensor | `t`, `Ex`, `Ey`, `Ez` | each `(n_snaps, nx, ny)` |
| population sensor with `"snap_interval"` in the JSON | `snap_t`, `snap_E`, `x`, `y`, optional `snap_E_comps` | `snap_E`: `(n_snaps, 3, nx, ny)` |

## Command line

```text
python plotting/plot_field_snapshots.py design_path [--monitor MONITOR] [--n N]
       [--component {Ex,Ey,Ez}] [--snap-t1 T1] [--snap-t2 T2]
       [--suffix SUFFIX] [--log] [--dyn-range DYN_RANGE]
```

| flag | default | meaning |
|---|---|---|
| `design_path` | **required** | design folder (holds `simulation_gpumeep/`) |
| `--monitor` | `snapshot_1` | sensor name; `pop_monitor` for the whole-cell `snap_E` field |
| `--n` | `3` | grid size (n×n) |
| `--component` | `None` | `Ex`, `Ey` or `Ez` alone; default is the total \|E\|² |
| `--snap-t1` | `None` | window start |
| `--snap-t2` | `None` | window end |
| `--suffix` | `""` | run suffix (`<monitor>_<suffix>.npz`) |
| `--log` | off | logarithmic colour scale |
| `--dyn-range` | `1e6` | log-scale span below the peak (6 decades) |

**Input:** `<design>/<backend dir>/<monitor>[_<suffix>].npz` (backend directory from [`sim_dir`](plot_populations.md#sim_dir)).
**Output:** `<design>/figures/field_snapshots_<monitor>[_<component>]<suffix>.png`.

```bash
python plotting/plot_field_snapshots.py data/lasing_testing/01_basic_test
python plotting/plot_field_snapshots.py data/lasing_testing/01_basic_test --monitor pop_monitor --log
```

![Intensity snapshots](img/field_snapshots_01_basic_test.png)

*Example output: `field_snapshots_snapshot_1.png` of `data/lasing_testing/01_basic_test` (2026-07-28).*

## Functions

### `plot_field_snapshots`

```python
plot_field_snapshots(design_path: str | Path,
                     monitor: str = "snapshot_1",
                     n: int = 3,
                     component: str | None = None,
                     t_range: tuple[float, float] | None = None,
                     suffix: str = "",
                     log: bool = False,
                     dyn_range: float = 1e6,
                     fig_dir: str | Path | None = None,
                     data_dir: str | Path | None = None) -> Path | None
```

| name | type | default | meaning |
|---|---|---|---|
| `design_path` | `str | Path` | **required** | design folder |
| `monitor` | `str` | `"snapshot_1"` | sensor name |
| `n` | `int` | `3` | grid size |
| `component` | `str | None` | `None` | `None` → \|Ex\|²+\|Ey\|²+\|Ez\|² over the stored components; `"Ex"`, `"Ey"`, `"Ez"` → that one alone |
| `t_range` | `tuple | None` | `None` | `(t_min, t_max)` |
| `suffix` | `str` | `""` | run suffix |
| `log` | `bool` | `False` | use `LogNorm(vmax/dyn_range, vmax)` |
| `dyn_range` | `float` | `1e6` | ratio between the top and bottom of the log scale |
| `fig_dir` | `str | Path | None` | `None` | output directory; `None` means `<design>/figures` |
| `data_dir` | `str | Path | None` | `None` | backend directory |

**Returns** the PNG path, or `None` if the file does not exist or holds no field snapshots (a message is printed).

**Raises** `ValueError` if `component` is not among the stored components, or (through [`pick_snapshots`](plot_populations.md#pick_snapshots)) if no snapshot lies in `t_range`.

Details:

- `abs()` is taken before squaring, so complex (DFT-sourced) arrays work.
- Axis coordinates are `x`/`y` from the file when their lengths match the field; otherwise pixel indices. The `2Dsnap` format saves no coordinates, so its grids are in pixels.
- With `log=True` the colour map is a copy of `magma` with `set_under` and `set_bad` set to the bottom colour. Without this, exact zeros (regions the pulse has not reached) are masked by `LogNorm` and render white.
- The colour scale is shared over the picked panels (linear: min to max; log: peak over the picked panels).

## Internal helpers

| helper | what it does |
|---|---|
| `_load_components(npz)` | `(components, times)`: `{Ex, Ey, Ez}` + `t` from the 2Dsnap format, or the `snap_E` slices named by `snap_E_comps` (default `["Ex", "Ey", "Ez"]`) + `snap_t`; `({}, [])` if neither |

## Gotchas

- The default monitor name `snapshot_1` is a convention, not read from the design JSON. [`plot_main_time`](plot_main_time.md) passes every JSON object whose `sensor_type` contains `snap`.
- Panel titles show `t` with one decimal; panels have no axis ticks.
