# `plotting/plot_simulation.py`

Plots **every sensor** of one design's raw simulation output (`simulation_<backend>/*.npz`, written by `run.py`'s sensors): DFT spectra, flux, snapshot grids, populations and far-field maps. It complements [`plot_main.py`](plot_main.md), which plots the characterization datasets.

Data are looked up in the local design first and then on the Orion mount (`~/Orion/resevoir/<path>`), so the same command works for runs done on the workbox or on smaug/Orion. Figures are always written to the **local** design's `figures/`, so plotting remote data never writes across the mount.

## Command line

```text
python plotting/plot_simulation.py design_path [--backend {gpumeep,meep}]
       [--suffix SUFFIX] [--fig-dir FIG_DIR] [--n N] [--log]
```

| flag | default | meaning |
|---|---|---|
| `design_path` | **required** | design folder relative to the repository root, e.g. `data/lasing_testing/01_basic_test` |
| `--backend` | `None` | only this backend's output (default: every one present) |
| `--suffix` | `""` | run suffix, as passed to `run.py` |
| `--fig-dir` | `<design>/figures` | output directory |
| `--n` | `3` | snapshot grid size (n×n) |
| `--log` | off | log-scale the intensity grids |

Run it from the repository root: the design path and the default figure directory are relative to the working directory.

**Inputs:** every `*.npz` in `<design>/simulation*/` locally and under `~/Orion/resevoir/<design>/simulation*/`, except `*_n2f_eq.npz` (near2far equivalence currents) and `lc_fields*`/`poisson*` (LC cache, Poisson solve).

**Outputs** (in `<fig-dir>`, or `<fig-dir>/<backend>/` when more than one backend directory has sensors):

| sensor kind (detected by keys) | figure |
|---|---|
| near2far (`E2` and `EH`) | `<sensor>_farfield_<backend>[_<suffix>].png` |
| flux (`fluxes`, or `freqs` + `flux`) | `<sensor>_flux_<backend>[_<suffix>].png` |
| DFT monitor (`freqs` + any of `Ex`, `Ey`, `Ez`) | `<sensor>_spectrum_<backend>[_<suffix>].png` |
| population (`N`) | `pop_timeseries<suffix>.png`, `pop_snapshots_<level><suffix>.png` (if `snap_N`), `field_snapshots_<sensor><suffix>.png` (if `snap_E`) |
| snapshot (`t` + any of `Ex`, `Ey`, `Ez`) | `field_snapshots_<sensor><suffix>.png` |

The checks run top to bottom; the first match wins. Unrecognised files print their first six keys.

```bash
python plotting/plot_simulation.py data/lasing_testing/01_basic_test
python plotting/plot_simulation.py <design> --backend meep --suffix v2 --log
```

## Module constants

| name | value | meaning |
|---|---|---|
| `ORION_ROOT` | `os.path.expanduser("~/Orion/resevoir")` | second data root (Orion CephFS, also written by smaug) |

## Classes

### `PlotSimulation`

```python
PlotSimulation(design_path: str | Path, backend: str | None = None,
               suffix: str = "", fig_dir: str | Path | None = None,
               log: bool = False, n: int = 3)
```

| name | type | default | meaning |
|---|---|---|---|
| `design_path` | `str | Path` | **required** | design folder, relative to the repository root |
| `backend` | `str | None` | `None` | `"gpumeep"` or `"meep"`; `None` plots every backend directory present |
| `suffix` | `str` | `""` | run suffix; `""` means plain `<sensor>.npz` |
| `fig_dir` | `str | Path | None` | `None` | output directory; `None` means `<design_path>/figures` |
| `log` | `bool` | `False` | log colour scale for snapshot grids |
| `n` | `int` | `3` | snapshot grid size |

Attributes: `rel` (design path string), `data_dir` (from `_resolve`; only informational), `backend`, `suffix`, `log`, `n`, `fig_dir`, `saved`.

Class attributes: `NON_SENSOR_SUFFIXES = ("_n2f_eq",)`, `NON_SENSOR_PREFIXES = ("lc_fields", "poisson")`.

#### `backend_dirs`

```python
ps.backend_dirs() -> list[Path]
```

Backend output directories holding npz, merged over the local tree and Orion. A directory name found in both roots resolves to the local copy; one that exists only on Orion is still used (with a message). With `backend` set, only `simulation_<backend>` is kept, which excludes the legacy plain `simulation/` directory.

#### `sensors`

```python
ps.sensors(bdir: Path) -> list[Path]
```

Sensor npz files in `bdir`, sorted, without the non-sensor files. With a suffix, only stems ending in `_<suffix>`.

#### `run`

```python
ps.run() -> list[Path]
```

Plots every sensor of every selected backend directory. A failing sensor prints `FAILED (<type>: <message>)` and the rest continue. The flat-or-split layout is decided only on directories that actually yield sensors, so the plain `simulation/` directory (LC cache) does not force a split. Returns `self.saved`.

## Internal helpers

| helper | what it does |
|---|---|
| `_resolve(rel)` (static) | local design if it has `simulation*/*.npz`, else the Orion one, else local |
| `_plot_one(npz, tag, bdir, fdir)` | dispatch on the keys (table above) |
| `_monitor_key(stem)` | sensor key from a file stem: strip `_<suffix>`, else strip trailing `_` |
| `_add(p)` | append a non-`None` path to `saved` and print it |
| `_plot_spectrum(d, name, tag, efields, fdir)` | \|E(λ)\| per component against λ = 1/f, as the L2 norm over all non-frequency axes |
| `_plot_flux(d, name, tag, fdir)` | flux against λ, zero line |
| `_plot_farfield(d, name, tag, fdir)` | `pcolormesh(x, y, E2)`, `inferno`, equal aspect, λ from `lam` |
| `_plot_population(name, keys, bdir, fdir)` | population time series, spatial snapshots (if `snap_N`), whole-cell field snapshots (if `snap_E`) |
| `_save(fig, stem, fdir)` | `<fdir>/<stem>[_<suffix>].png` at 150 dpi, `tight_layout` |

The backend tag is the directory name without `simulation_`; the legacy `simulation/` directory is tagged `meep`.

## Gotchas

- With an empty suffix, `sensors()` keeps **every** npz, including suffixed runs (`out_v2.npz` is plotted as a sensor named `out_v2`).
- `_plot_population` always reads `pop_monitor[_<suffix>].npz` for the time series and snapshots, whatever the population sensor is called.
- Population and snapshot figures append the suffix without an underscore (see [`plot_populations`](plot_populations.md#gotchas)), while spectrum/flux/far-field figures add `_<suffix>`.
- Only one Orion root is searched; the Validator's other mirrors (lips, Nextcloud) are not.
