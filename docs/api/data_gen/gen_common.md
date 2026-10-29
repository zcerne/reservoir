# `data_gen/_gen_common.py`

The shared engine of every characterization dataset generator. It provides

1. [`open_reservoir`](#open_reservoir): load a fixed design once and return `forward(E)`, which runs one full SimpleSim relax + FDTD for an input amplitude vector and returns the complex readout field;
2. the **index/assemble** work-item pattern ([`run_mode`](#run_mode), [`save_part`](#save_part), [`load_parts`](#load_parts)): each forward run writes one part file at once, and a final step gathers the parts into the dataset npz;
3. the common CLI flags ([`add_common_args`](#add_common_args), [`add_extras_args`](#add_extras_args)) and the per-sample extras ([`_load_extras`](#_load_extras), [`collect_extras`](#collect_extras)).

Every forward is a full FDTD per probe. That is required for a nonlinear (gain) reservoir; there is no T-matrix shortcut here.

## Import-time side effects

Importing the module

- inserts the repo root into `sys.path`;
- sets, unless already set, the JAX persistent compilation cache:

| variable | default set here |
|---|---|
| `JAX_COMPILATION_CACHE_DIR` | `~/.cache/jax_compile` |
| `JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS` | `1` |
| `JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES` | `0` |

Reason (code comment): GPUmeep compiles the FDTD as one `lax.scan`; for heavy designs (DBR mirrors + multilevel gain + monitors) XLA needs 20+ minutes. `forward()` rebuilds the simulation for every sample, so without a cache the compile is paid per sample. A py-spy dump of a "hung" worker on 2026-07-30 was sitting in `backend_compile_and_load`. On lips, point the cache at `/project` (the lips Slurm scripts do).

These variables must be set before `jax` is imported anywhere, which is why this happens at module import.

## Work-item modes

| flag | behaviour |
|---|---|
| `--count` | print the number of work items and exit (for `sbatch --array=0-(N-1)`) |
| `--index K` | run item K → `<out>.parts/part_K.npz` |
| `--batch B --batch_size S` | run items `[B·S, min(B·S+S, N))` in one process; never assembles |
| `--assemble` | gather all parts → `<out>.npz` (master only) |
| *(none)* | serial: loop over all items (high→low with `--reverse`), part-save each, then assemble |
| `--skip_existing` | in every mode, skip an item whose part file already exists |

`--reverse` lets a second worker run backwards and meet a forward array in the middle; `--skip_existing` makes them skip each other's finished items. Every part is written as soon as its forward finishes, so a killed job loses only unfinished items.

## Functions

### `open_reservoir`

```python
open_reservoir(path, components, out_sensor=None, full_sensor=False,
               with_extras=False, n_sources=None, n2f_lam="0.55",
               drop_sensors=DROP_SENSOR_TYPES, keep_sensors=()) -> (forward, n_strips, is_master)
```

| parameter | type | default | meaning |
|---|---|---|---|
| `path` | str | — | design folder (`simulation_data.json`) |
| `components` | list[str] | — | field components to return, e.g. `["Ey"]` or `["Ex", "Ey", "Ez"]`; order is kept |
| `out_sensor` | str \| None | `None` | read this sensor's npz instead of `monitor_2` (typically a near2far map) |
| `full_sensor` | bool | `False` | with a near2far `out_sensor`: return the whole map `(nx, ny)` per component instead of its last column |
| `with_extras` | bool | `False` | after each run, fill `forward.extras` from [`_load_extras`](#_load_extras) |
| `n_sources` | int \| None | `None` | override the number of input strips (in memory; SimpleSim lays out strips from the amplitude-list length) |
| `n2f_lam` | str | `"0.55"` | which near2far wavelengths reach the readout: one value, a comma list, or `"all"` |
| `drop_sensors` | str | [`DROP_SENSOR_TYPES`](#module-constants) | monitor **types** removed from every forward; `""`/`None` keeps all |
| `keep_sensors` | iterable[str] | `()` | monitor **keys** exempt from the drop; `out_sensor` is always kept |

Returns:

| value | meaning |
|---|---|
| `forward` | callable `forward(E) -> ndarray \| None` (below) |
| `n_strips` | number of input channels |
| `is_master` | `True` on the MPI master rank (MEEP), always `True` for GPUmeep |

**Backend.** `cfg.get("solver", "meep")`, overridden by the environment variable `RESERVOIR_SOLVER`. `gpumeep`, `gpu` and `gpumma` mean GPUmeep; anything else means MEEP. So the same JSON runs MEEP on CPU nodes and GPUmeep on a GPU without editing.

**Input channels.**

- Default: **strips of one segmented source**. The driven source is the first key in JSON order with `class: "source"` that is not `source_2`. For `02_adding_pump` this is `source_1` (the signal), not `source_pump`. `n_strips = len(amplitude)` if the amplitude is a list, else 1.
- `"sweep_sources": ["source_1", "source_2", ...]` in the design JSON (opt-in since 2026-09-01): each named source object is one channel and gets one scalar amplitude per run. This allows co-located channels, or channels that differ in wavelength or polarisation. Names that are not sources raise `SystemExit`. Combining `sweep_sources` with `n_sources` raises `SystemExit` (the channel count is the number of named sources).

**Scratch tag.** All forwards write to `simulation_<backend>/` with `suffix = $SIMPLESIM_SCRATCH_TAG` (default `fwd`). Concurrent processes on the same design **must** use different tags, or they overwrite each other's monitor npz between the run and the read-back.

**Monitors dropped.** Every monitor whose `type` is in `drop_sensors` (and whose key is not kept) is removed through a SimpleSim `{key: None}` override (the object is dropped and struck from `object_order` for this run; the JSON on disk is untouched). Every remaining `population` monitor gets `snap_interval: 0`, keeping only the small N(t) trace. The master prints the dropped keys once.

#### `forward(E)`

```python
forward(E) -> np.ndarray | None
```

1. `E = np.asarray(E)`. If `E` has a non-zero imaginary part and the backend is not MEEP, raise `ValueError` (GPUmeep CW sources are `sin(ωt)·amp` with a real amp and would silently drop the phase). On MEEP a complex entry is passed as `complex(x)`: a phase-encoded drive $\operatorname{Re}[A e^{i\varphi} e^{-i\omega t}]$. Real entries are passed as `float`.
2. Overrides: `{src_key: {"amplitude": [E_0, ..., E_{n-1}]}}`, or one `{key: {"amplitude": E_i}}` per `sweep_sources` entry, plus the monitor drops and `snap_interval: 0`.
3. `Simulation(path, backend, suffix=tag, overrides=ov)`, `sim.relax()` (loads the cached LC field if valid), `sim.run(empty=False)`.
4. Non-master ranks return `None` here. All ranks run the FDTD (an MPI collective), but MEEP writes the monitor and near2far files from the master only.
5. With `with_extras`, `forward.extras = _load_extras(...)`.
6. Readout:
    - **near2far `out_sensor`** (npz has `EH`): `EH` is `(nx, ny, 6)` or, when the monitor was given `lam_range`+`n_lam`, `(n_lam, nx, ny, 6)`. The frequencies kept are chosen by `n2f_lam` against the npz `lams` (nearest bin per value; all bins for `"all"`; bin 0 if `lams` is absent). Component index map: `Ex 0, Ey 1, Ez 2, Hx 3, Hy 4, Hz 5`. Default return: `concat over components c, then over selected wavelengths k, of EH[k][-1, :, c]` (the far screen's last x-column, 1-D in y). With `full_sensor`: `EH[k][:, :, c].ravel()` (whole map, C order).
    - **any other npz** (`out_sensor` without `EH`, or the default `monitor_2_<tag>.npz`): for each requested component, the full array raveled; a component missing from the file is replaced by zeros of the shape of the last component found. Results are concatenated in `components` order.

The output is always the **raw complex field**. Intensity is applied, if at all, at assemble time.

!!! warning "Layout of `output`"
    The vector is component-major: it splits into `len(components)` equal blocks. For the `monitor_2` readout each block is the whole `(n_lam, n_y)` DFT array raveled, i.e. every wavelength bin of that monitor, not one bin. For near2far, each block is the selected wavelengths laid end to end.

### `_load_extras`

```python
_load_extras(out_dir, out_sensor, suffix) -> dict
```

Everything worth keeping per sample beyond the readout vector. Missing files are skipped.

| prefix | source file | content |
|---|---|---|
| `m2_*` | `monitor_2_<suffix>.npz` | monitor_2's complex DFT fields (e.g. `m2_Ex/Ey/Ez` of shape `(n_lam, n_y)`, `m2_freqs`); the in-cell spectral readout |
| `eq_*` | `<out_sensor>_n2f_eq_<suffix>.npz` (fallback `<out_sensor>_n2f_eq.npz`) | near2far equivalence currents; the far field can be re-rendered from them at any distance or angle without re-running FDTD. The MEEP backend does not write them |
| `pop_*` | `pop_monitor_<suffix>.npz` (fallback `pop_monitor.npz`) | population monitor: `t`, `N`, and with `snap_interval > 0` also `snap_t`, `snap_N`, `snap_E` |
| `ls_*` | `line_snap_<suffix>.npz` | time-domain line record at monitor_2 (`t`, `Ex`, `Ey`, `Ez`, each `(n_t, n_y)`) |

The `pop_` and `ls_` extras appear only if those monitors were kept (`--keep_sensors`), because `population` and `1Dsnap` are dropped by default.

### `collect_extras`

```python
collect_extras(parts, reserved=()) -> dict
```

Folds per-part extras into `savez` keyword arguments. For every key of the first part that is not in `reserved` and not `idx`: if every part has it and all values are equal (same shape, `array_equal`), store one copy (geometry keys such as `m2_freqs`, `eq_ys`, `eq_dx`); otherwise stack along a new leading axis. A key missing from any part is skipped, so a set mixing parts with and without extras degrades gracefully.

### `report_extras`

```python
report_extras(tag, extra, n_parts) -> None
```

Prints how many extras are per-sample (leading dimension `n_parts`) and how many are shared. Silent if `extra` is empty.

### `add_extras_args`

```python
add_extras_args(ap, default=True) -> None
```

Adds `--extras` (store_true, default `default`), `--no_extras` (store_false into `extras`), and `--n2f_lam` (default `"0.55"`).

### `save_part`

```python
save_part(out_path, k, is_master, **arrays) -> None
```

Master only: `np.savez(<out_path>.parts/part_{k:06d}.npz, idx=k, **arrays)`, creating the directory.

### `part_exists`

```python
part_exists(out_path, k) -> bool
```

True if `<out_path>.parts/part_{k:06d}.npz` exists.

### `load_parts`

```python
load_parts(out_path) -> list[dict]
```

Loads every `part_*.npz` (`allow_pickle=True`) into dicts sorted by `idx`. Raises `SystemExit` if there are no parts, or if the indices are not exactly `0..n-1` (lists the first missing indices).

### `run_mode`

```python
run_mode(args, n_items, run_one, assemble, is_master, out_path=None) -> int
```

Dispatches the modes in the table above. `run_one(k)` must run one forward and call `save_part`; `assemble()` builds the final npz. `out_path` enables `--skip_existing` for every generator (before 2026-07-29 it was implemented only inside `generate_ipc_data.py`). Prints progress lines `[gen] batch B: i/n (idx k/N)` or `[gen] serial i/N (idx k)` on the master, with `[skipped, part exists]` for skipped items. Returns 0; an `--index` or `--batch` outside the range raises `SystemExit`.

### `add_common_args`

```python
add_common_args(ap) -> None
```

| flag | type | default | meaning |
|---|---|---|---|
| `--index` | int | `None` | run one work item |
| `--batch` | int | `None` | run batch B |
| `--batch_size` | int | `50` | items per batch |
| `--assemble` | flag | off | combine parts → final npz |
| `--count` | flag | off | print the number of work items |
| `--components` | str | `Ey` | comma-separated components (`Ey[,Ex,Ez]`) |
| `--out_sensor` | str | `None` | sensor key read instead of `monitor_2` |
| `--n_sources` | int | `None` | override the strip count (in memory) |
| `--drop_sensors` | str | `DROP_SENSOR_TYPES` | monitor types dropped from every forward; `''` keeps all |
| `--keep_sensors` | str | `""` | comma-separated monitor keys exempt from the drop |
| `--seed` | int | `0` | probe-table seed |
| `--reverse` | flag | off | serial mode: iterate high → low |
| `--skip_existing` | flag | off | skip items whose part exists |

The `--out_sensor` help text says "near2far map -> E2 last column"; the code returns the complex `EH` field, not `E2`.

### `_parts_dir`

```python
_parts_dir(out_path) -> str
```

`out_path + ".parts"`.

## Module constants

| name | value | meaning |
|---|---|---|
| `DROP_SENSOR_TYPES` | `"2Ddft,1Dsnap,2Dsnap,0Dsnap,population"` | monitor types dropped by default. Whole-cell DFT maps, snapshots and population traces are single-run diagnostics that SimpleSim writes per sample and nothing deletes; on 2026-09-13 that scratch (field_map 27 MB + pop_monitor 39 MB per sample) reached 85 GB, filled the lips `/home` quota and silently killed two arrays. The readout (1Ddft `monitor_1`/`monitor_2`, near2far, flux) is never dropped |

## Gotchas

- `forward()` rebuilds the simulation every call; the LC relaxation is loaded from the cache (`simulation/lc_fields_*.npz`). Relax the design once (e.g. `python run.py <design> --relax-only`) before launching an array, or every task relaxes.
- `monitor_2` is assumed to exist when no `out_sensor` is given.
- `components` missing from every file make `zeros` stay `None`, which then becomes an object array; ask only for components the monitor records.
- The docstring still describes the engine as "SimpleSim's ReservoirSimulation (class_simulation.py)"; the code imports `simplesim.Simulation as ReservoirSimulation`.
