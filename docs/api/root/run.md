# `run.py`

The single-design runner. It is a thin wrapper over the SimpleSim library: it builds a plain `simplesim.Simulation` for one design folder, registers the reservoir-only `symbols` source type, and runs the three SimpleSim stages (LC relax, FDTD, plots). There are no reservoir-specific object classes on this branch; every geometry object comes from SimpleSim.

```bash
python run.py data/test2D                       # relax + FDTD + plots
python run.py data/test2D --backend meep        # override the design's "solver"
python run.py data/test2D --relax-only          # LC relaxation only
python run.py data/test2D --plot                # figures from saved npz
python run.py data/test2D --suffix v30          # tag every OUTPUT file
python run.py data/test2D --design-suffix v30   # separate LC-relax design variant
```

The usage block above is the module docstring. `data/test2D` is the docstring's example name; that folder is not in the current `data/` tree.

## CLI

| flag | type | default | meaning |
|---|---|---|---|
| `design` (positional) | path | — | design folder with `simulation_data.json` |
| `--backend` | `meep` \| `gpumeep` | `None` | engine; `None` = [`_design_backend`](#_design_backend): `RESERVOIR_SOLVER`, else the JSON `solver`, else `backend`, else `meep` |
| `--precision` | `fp32` \| `fp64` | `fp64` | GPUmeep field precision; ignored by MEEP |
| `--relax-only` | flag | off | stop after `sim.relax()` |
| `--force-relax` | flag | off | `sim.relax(force=True)`: re-relax even if a valid LC cache exists |
| `--empty` | flag | off | `sim.run(empty=True)`: vacuum reference run (no geometry), written to `simulation_<backend>_empty/` |
| `--plot` | flag | off | only `sim.plot()` from the saved npz files, no relax and no FDTD |
| `--suffix` | str | `""` | appended as `_<suffix>` to every saved and searched output file (sensor npz, figures) |
| `--design-suffix` | str | `""` | selects/saves a distinct LC-relax variant `lc_fields_<key>_<design-suffix>.npz` |
| `--signal-amp` | float | `None` | in-memory override `{"source_1": {"amplitude": X}}` |
| `--tone-amp` | float | `None` | in-memory override of `source_1` **and** `source_2` amplitude, both to X (per-tone amplitude of a two-tone drive; the beat peak is 2X) |

`--signal-amp` and `--tone-amp` are mutually exclusive; passing both exits with `pass --signal-amp OR --tone-amp, not both`.

## What it does

1. `_ensure_simplesim()` puts SimpleSim on `sys.path`.
2. `symbols_source.register()` adds the `symbols` source type (see [`symbols_source`](symbols_source.md)).
3. Resolves the backend (`--backend`, else `_design_backend(design)`), prints it, and builds `Simulation(design, backend, precision, suffix, design_suffix, overrides)`.
4. With `--plot`: `sim.plot()` and return. Otherwise `sim.relax(force=--force-relax)`; with `--relax-only` return; then `sim.run(empty=--empty)` and `sim.plot()`.

Outputs are SimpleSim's: `simulation/lc_fields_<key>[_<design-suffix>].npz`, `simulation_<backend>/<sensor>[_<suffix>].npz`, `figures/`, and a `results/<time>_<label>/` run folder (see [Data and designs](../../user-guide/data-and-designs.md)).

## Functions

### `_design_backend`

```python
_design_backend(design: str) -> str
```

`"gpumeep"` or `"meep"`: `RESERVOIR_SOLVER` if set, else the JSON `solver`, else `backend`, else `meep`; `gpu`/`gpumma` count as `gpumeep`. Same rule as [`open_reservoir`](../data_gen/gen_common.md#open_reservoir).

### `_ensure_simplesim`

```python
_ensure_simplesim() -> None
```

Makes `import simplesim` work without `PYTHONPATH`. Returns at once if `simplesim` is already imported. Otherwise it tries, in order:

1. `$SIMPLESIM_PATH`;
2. walking up from the directory of `run.py`, at each level `<dir>/SimpleSim/gitcode` and `<dir>/SimpleSim`;
3. `~/Nextcloud/Doktorski/Projects/SimpleSim/gitcode`.

The first candidate that contains a `simplesim/` directory is inserted at `sys.path[0]`. If none matches it raises `ModuleNotFoundError("SimpleSim not found — set SIMPLESIM_PATH to its gitcode dir")`.

Every dataset generator also calls this function through [`open_reservoir`](../data_gen/gen_common.md#open_reservoir), so the same lookup applies on the clusters.

### `main`

```python
main() -> None
```

Parses the CLI above and runs the stages. No return value.

## Gotchas

!!! note "The JSON key `solver`"
    The Reservoir design JSONs name their engine with `"solver"`; SimpleSim reads only `"backend"`. Since commit `bfd2d81` `run.py` resolves the backend itself, like [`open_reservoir`](../data_gen/gen_common.md#open_reservoir), so `python run.py <design>` runs GPUmeep when the JSON says `"solver": "gpumeep"` (before, it ran MEEP).

!!! warning "A scalar override replaces an amplitude list"
    SimpleSim builds one strip per entry when a source `amplitude` is a list, and one uniform source when it is a scalar. `--signal-amp X` writes the scalar `X`, so a design whose `source_1` has a list of strip amplitudes is run as **one** uniform source. Use the dataset generators (which keep the list length) for strip-resolved drives.

- The `symbols` source type works only on the MEEP backend (see [`symbols_source`](symbols_source.md)); the `mem_*` designs say `"solver": "gpumeep"`, so run them with `--backend meep` (otherwise `NotImplementedError`).
- `--plot` still constructs the `Simulation`, which imports the engine module (MEEP or GPUmeep); SimpleSim does this even for plot-only use.
