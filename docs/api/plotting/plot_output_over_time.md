# `plotting/plot_output_over_time.py`

Input and output against time (1-D) for the memory and pulse designs (`data/memory_testing/`). The n1–n7 characterizations reduce a run to scalars; this figure keeps the time axis, which is where fading memory is visible: how long an input feature stays legible in the output after the drive has moved on.

- **Top panel:** the drive u(t), **rebuilt from the source description** in `simulation_data.json`. Nothing about u is stored on disk.
- **Bottom panel:** the raw field at the point sensor (grey), and the envelope √⟨E²⟩ smoothed over two optical periods (red). The envelope uses the same definition as [`analysis_T/memory_curve.py`](../analysis_T/memory_curve.md) and [`echo_energies.py`](../analysis_T/echo_energies.md) (per the module docstring), so the figure shows what those analyses consume.

Used by [`plot_main_time`](plot_main_time.md).

## Command line

```text
python plotting/plot_output_over_time.py --path PATH [--fig-dir FIG_DIR]
       [--component COMPONENT] [--t-max T_MAX] [--suffix SUFFIX]
```

| flag | default | meaning |
|---|---|---|
| `--path` | **required** | design directory (has `simulation_data.json`) |
| `--fig-dir` | `<path>/figures` | output directory |
| `--component` | `Ey` | stored polarization to plot |
| `--t-max` | `None` | truncate the time axis |
| `--suffix` | `""` | appended to the output file name |

**Inputs:** `<path>/simulation_data.json`; `point_snap.npz` with keys `t` and the component, found by [`find_snapshot`](#find_snapshot).
**Output:** `<fig-dir>/output_over_time<suffix>.png` (150 dpi).

```bash
python plotting/plot_output_over_time.py --path data/memory_testing/mem_R0.5_p150_s0
python plotting/plot_output_over_time.py --path data/memory_testing/decay_p150_R0.5
```

![Output over time](img/output_over_time_mem_R0.5_p150_s0.png)

*Example output: `data/memory_testing/mem_R0.5_p150_s0` (2026-07-30).*

## Module constants

| name | value | meaning |
|---|---|---|
| `SNAP_DIRS` | `("simulation_meep", "simulation_gpumeep", "simulation")` | backend directories searched, in order. MEEP comes first because only MEEP has `CustomSource`, so the symbol runs are always MEEP runs |
| `SNAP_NAME` | `"point_snap.npz"` | point-sensor file name |
| `SMOOTH_PERIODS` | `2.0` | envelope window in optical periods |
| `GAUSSIAN_CUTOFF` | `5.0` | MEEP `GaussianSource` peaks this many widths after `start_time` |

## Functions

### `envelope`

```python
envelope(sig: np.ndarray, dt: float, periods: float = SMOOTH_PERIODS,
         lam: float = 0.55) -> np.ndarray
```

`sig²` convolved with a boxcar of `w = max(3, round(periods · lam / dt))` samples (`mode="same"`). With c = 1 the optical period equals `lam` in MEEP time units. Returns the smoothed intensity, not its square root.

### `find_snapshot`

```python
find_snapshot(folder: str | Path) -> Path | None
```

First existing `<root>/<sub>/point_snap.npz`, with `root` running over the folder itself and then [`Validator._mirror_candidates(folder)`](../characterization/class_reservoir_validator.md#validator) (Orion, the Nextcloud checkout, `~/resevoir`, `~/Lips/resevoir`, and `~/Lips_project/reservoir_runs/<design>`, or `RESERVOIR_DATA_ROOTS` if set), and `sub` over `SNAP_DIRS`. Each existence check runs under `Validator._guard`, a 2 s timeout, so a frozen sshfs mount counts as "not there". Returns `None` if nothing is found.

Imports `characterization.class_reservoir_validator`, so the repository root must be on `sys.path`; the module inserts it at import time.

### `input_signal`

```python
input_signal(cfg: dict, t: np.ndarray) -> tuple[np.ndarray, str]
```

`(u(t), label)` on the snapshot time grid, rebuilt from the drive source (see `_drive_source`). The amplitude is `amplitude` (first element if it is a list; default 1.0).

| `source_type` | reconstruction |
|---|---|
| `"symbols"` | `symbol_sequence(seed, n_sym, amp_range)` from [`symbols_source`](../root/symbols_source.md#symbol_sequence), held for `symbol_length` time units each, times the amplitude, and set to 0 after `end_time` (default `run_until`, else the last time). `seed` default 0, `amp_range` default `[0.5, 1.5]` |
| `"gaussian"` | `amp · exp(-½((t − t0)/w)²)` with `t0 = start_time + 5w`. `w` = `width`; else `1/fwidth`; else `fwidth = 1/(lam − dlam) − 1/(lam + dlam)` from `lam`/`dlam`; else `w = 5.0` |
| anything else | zeros, with the label "`source_type '<kind>' not reconstructable`" |

If there is no drive source at all, it returns zeros and "input (no signal source found)".

### `plot_output_over_time`

```python
plot_output_over_time(folder: str | Path, fig_dir: str | Path | None = None,
                      component: str = "Ey", suffix: str = "",
                      t_max: float | None = None,
                      mark_symbols: bool = True) -> Path
```

| name | type | default | meaning |
|---|---|---|---|
| `folder` | `str | Path` | **required** | design directory |
| `fig_dir` | `str | Path | None` | `None` | output directory; `None` means `<folder>/figures` |
| `component` | `str` | `"Ey"` | field component read from `point_snap.npz` |
| `suffix` | `str` | `""` | output file-name suffix (not a run suffix: the input is always `point_snap.npz`) |
| `t_max` | `float | None` | `None` | keep `t <= t_max` |
| `mark_symbols` | `bool` | `True` | grey vertical lines at every symbol boundary `k · symbol_length` |

Two stacked panels sharing the time axis (height ratio 1 : 1.6). The title shows the folder name and the pump amplitude (the first source with `source_type: "continuous"`) if it is a number. The envelope wavelength is the drive source's `lam` (default 0.55).

**Raises** `FileNotFoundError` if no `point_snap.npz` is found; `KeyError` if the component is not stored.

## Internal helpers

| helper | what it does |
|---|---|
| `_drive_source(cfg)` | the signal source: skips entries without `source_type` and `"continuous"` ones (the pump); among the rest, the first one or the last whose key ends in `_1` |

## Gotchas

- Only the **first point** of the sensor is plotted (`reshape(len(t), -1)[:, 0]`), and the field is cast to `float`.
- The suffix does not select a run: a suffixed run's `point_snap_<suffix>.npz` is never read.
- The `"symbols"` reconstruction must stay identical to how the run built its drive; it relies on `symbols_source.symbol_sequence` being deterministic in `seed`.
