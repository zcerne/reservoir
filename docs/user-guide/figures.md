# Regenerating figures

All figures come from the scripts in `plotting/` ([full list](../api/plotting/index.md)). They read finished data (characterization datasets, sensor npz files, assembled sweeps) and never run a simulation. Run them from the **repository root** with the repository's Python environment:

```bash
cd ~/Nextcloud/Doktorski/Projects/Reservoir/gitcode
python plotting/plot_main.py --path data/final_reservoir_comparison/05_adding_mirror
```

Several scripts resolve paths relative to the working directory (`plot_simulation.py`, `test.py`, the positional `out.png` of the Nd:YAG scripts), and the drivers import their helpers with plain `from plot_populations import …`. Both work when the script is started as `python plotting/<script>.py` from the root.

Dependencies: NumPy and matplotlib only, plus `ffmpeg` (or pillow, with `--gif`) for [`animate_field_snapshots.py`](../api/plotting/animate_field_snapshots.md). No script imports MEEP, JAX or SimpleSim at import time. [`plot_signalmod_sweep.py`](../api/plotting/plot_signalmod_sweep.md)'s unused band branch needs NumPy ≥ 2.0 (`np.trapezoid`).

## Which script for which figure

| you want | run |
|---|---|
| every characterization figure of a design (n1–n7, MODES, sweep, summary) | `python plotting/plot_main.py --path <design>` |
| the same for a drive variant (`harmonics_a10.npz`, `ipc_a10.npz`, …) | `… --suffix _a10` |
| the same on the signal polarizations only | `… --components Ex,Ey` |
| input/output traces, populations and snapshot grids of a memory run | `python plotting/plot_main_time.py --path <design>` (or a group dir with `--all`) |
| one figure per sensor of a raw run | `python plotting/plot_simulation.py <design>` |
| a movie of a 2Dsnap monitor | `python plotting/animate_field_snapshots.py <design>` |
| only the IPC bars at several drives | `python plotting/plot_ipc_by_drive.py --path <design> --drives 50 100` |
| a study figure (XOR, KR/GR, pump channel, …) | the matching one-off script; most have fixed inputs, see its page |

## Where figures go

| script type | default output |
|---|---|
| drivers and figure functions (`plot_main`, `plot_main_time`, `plot_simulation`, `plot_populations`, `plot_field_snapshots`, `animate_field_snapshots`, `plot_output_over_time`, `plot_ipc_by_drive`, `plot_voltage_reservoir`) | `<design>/figures/` (override with `--fig-dir`) |
| cross-design analysis scripts (IPC, XOR, KR/GR, harmonics, pump, amplitude sweeps) | `<repo>/data/reservoir_types/<name>.png` plus `.pdf` (and `.json` or `stats_*.npz` for some); override with `--out` where available |
| `plot_ipc_drive_comparison` | `data/reservoir_types/res_iso_gain/05/figures/` (`--figdir`) |
| Nd:YAG scripts (`plot_sweep64_harmonics`, `plot_twotone_spectrum`, `plot_strip_spread`, `plot_signalmod_*`) | the positional `out.png` |

`<repo>` is the checkout that holds the script, except in `balance_*`, `dambre_*`, `harm_*` and `nn_ipc_1000`, which hard-code `REPO = /home/ziga/Nextcloud/Doktorski/Projects/Reservoir/gitcode` and therefore always write into the Nextcloud checkout.

`data/**` is git-ignored except `simulation_data.json`, `.gitkeep` and `data/GENERATED.md`, so figures are **never committed**. They reach other machines only through Nextcloud sync.

### Where the data come from

The Nextcloud checkout versions only the design descriptors; the `.npz` payloads normally sit on a cluster mount. Data discovery differs per script:

| script | searches |
|---|---|
| `plot_main` (through the [Validator](../api/characterization/class_reservoir_validator.md#validator)) | per dataset file: local `<design>/datasets/`, then the same design under `~/Orion/resevoir`, `~/Nextcloud/Doktorski/Projects/Reservoir/gitcode`, `~/resevoir`, `~/Lips/resevoir` (matched on the `data/…` part of the path), then `~/Lips_project/reservoir_runs/<design name>`. `RESERVOIR_DATA_ROOTS` (`:`-separated) replaces the first list. Each probe has a 2 s timeout, so a frozen sshfs mount counts as missing |
| `plot_output_over_time`, `plot_main_time` | the same mirror list, for `point_snap.npz` |
| `plot_simulation` | local design, then `~/Orion/resevoir/<design>` only |
| `plot_populations`, `plot_field_snapshots`, `animate_field_snapshots` | the local design only (or an explicit `data_dir` / `--data-dir`) |
| one-off scripts | the paths given or hard-coded, no fallback |

Figures always land in the local design (or `--fig-dir`), never on the mount.

### Mirroring into Nextcloud

The user reads results on a laptop that syncs the Nextcloud checkout, so anything left only on Orion or lips is invisible there. Standing rule (from the project's working notes): as the **last step of every dataset assembly or figure regeneration**,

1. copy the assembled `datasets/*.npz` (and readout JSONs) into the matching design under `~/Nextcloud/Doktorski/Projects/Reservoir/gitcode/data/…` (skip `.parts` directories; large files are fine, copy in the background);
2. run `plotting/plot_main.py --path <Nextcloud design dir>`, or copy the figures over.

Because the Validator falls back to the mirrors, step 2 also works without step 1; the figures are then written into the Nextcloud design while the data stay on the cluster.

## Common flags

| flag | scripts | meaning |
|---|---|---|
| `--path` | `plot_main`, `plot_main_time`, `plot_output_over_time`, `plot_ipc_by_drive`, `plot_ampsweep_*`, `plot_pump_even_channel`, `plot_voltage_reservoir` | design directory |
| `design_path` (positional) | `plot_simulation`, `plot_populations`, `plot_field_snapshots`, `animate_field_snapshots` | design directory |
| `--fig-dir` / `--figdir` | drivers, `plot_ipc_by_drive` / `plot_ipc_drive_comparison` | output directory |
| `--out` | analysis scripts | figure path; `.pdf` (and `.json`) are written beside it |
| `--suffix` | `plot_main` | **dataset-variant** suffix (`_a10` → `harmonics_a10.npz`); figures and stats carry it |
| `--suffix` | `plot_simulation`, `plot_populations`, `plot_field_snapshots`, `animate_field_snapshots` | **run** suffix (`<sensor>_<suffix>.npz`, as passed to `run.py`) |
| `--suffix` | `plot_output_over_time` | output file-name suffix only |
| `--component(s)` | `plot_main` | polarization subset (`Ey`, `Ex,Ey`); tags files `_Ey`, `_ExEy` |
| `--component` | `plot_main_time`, `plot_output_over_time`, `plot_field_snapshots`, `animate_field_snapshots` | one stored component |
| `--max-degree` | IPC scripts | highest polynomial degree of the IPC targets |
| `--n`, `--snap-t1`, `--snap-t2`, `--log` | snapshot plotters | grid size, time window, log colour scale |

## Conventions

### Format and size

| family | dpi | extras |
|---|---|---|
| `plot_main` figures, n1–n7 functions, single-source sweep, `plot_ipc_by_drive`, `plot_ipc_drive_comparison`, voltage reservoir, Nd:YAG scripts, `dambre_*`, `harm_*`, `balance_block01_a50_100`, `nn_ipc_1000` | 140 | PNG only |
| snapshot grids, population plots, `plot_simulation`, `plot_output_over_time` | 150 | PNG only |
| analysis scripts from August 2026: `ipc_degree_field_vs_intensity`, `plot_ipc_spectra`, `plot_ipc_summed_intensity`, `plot_encoding_parity`, `plot_kr_gr_spectra`, `xor_01_vs_05`, `xor_encoding_02`, `plot_pump_*`, `plot_pumponly_inversion`, `plot_ampsweep_*` | 160 | PNG + PDF |
| `animate_field_snapshots` | 110 (`--dpi`) | mp4 (yuv420p, even size) or gif |

Every figure is saved with `bbox_inches="tight"` except the Nd:YAG and `balance_block01` scripts. Typical widths are 6–7 in for one panel, 10–11 in for two, 14–16 in for three.

### Colours

| use | colour map / colours |
|---|---|
| field intensity snapshots, \|output\|² over a sweep, N3 inversion maps | `magma` |
| population snapshot grids (default), far field, \|E\| of the electrostatic field, strip spread | `inferno` |
| signed field (movies), electric potential | `RdBu_r`, symmetric limits |
| angles (E-field angle, director φ) | `hsv` (cyclic) |
| profiles at several times | `viridis` samples |
| polarizations in the study scripts | Ex `#2a72c4` (marker `o`), Ey `#e08a1e` (`s`), Ez `#9b4dca` (`^`); markers are a second encoding besides colour |
| field vs intensity readout | `#2a72c4` vs `#e08a1e` |
| two designs side by side | `#0a6ebd`, `#d1701a` (fixed order) |
| drive 50 vs 100 | `#3b6fd4`, `#e07b39` |
| n4 bin classes | dc grey, fundamental C0, harmonic C1, intermod C2, other C3 |
| driver figures | the matplotlib cycle C0–C3 |

### Scales and labels

- The characterization figures put the verdict in the title: `… -> LINEAR` or `-> NONLINEAR`.
- The n4 figure is normalised to the fundamental power (% of fundamental) and pins every log axis to 1e-7–3000 %, so figures of different runs compare by eye. Zero-power classes sit on the floor and are labelled `0`.
- Snapshot grids share one colour scale over the panels; movies keep one scale for the whole run (per-frame scaling makes a decaying pulse look constant). Log scales are clamped to `--dyn-range` below the peak.
- Far-field maps are drawn on a linear scale.
- Time is in MEEP units (t.u.; 1 t.u. = 3.33 fs at a = 1 µm), wavelength in µm.
- Labels use matplotlib mathtext, which is a LaTeX subset: amsmath macros such as `\bmod` or `\binom` fail when the figure is drawn, not at import.

### IPC figures

IPC totals compare only at the **same channel count and the same `max_degree`**:

| source | channels | `max_degree` |
|---|---|---|
| `Validator.dambre` (`plot_main`) | PCA, `min(F, max(4, M // 10))`, cut at the numerical rank | 3 |
| `plot_ipc_by_drive`, `plot_ipc_drive_comparison`, `ipc_degree_field_vs_intensity`, `plot_encoding_parity`, `plot_ipc_summed_intensity` | same PCA rule | 5 (default) |
| `dambre_drive_sweep`, `dambre_ez_effect` | PCA capped at k = 40 | 5 (3 for sets under 1000 probes) |
| `nn_ipc_1000` | `dambre_ipc`'s own even subsample (default `max(8, M // 10)`) | 5 |

Field and intensity readouts see complementary halves of the target family: \|E\|² is even in the drive, so its odd-degree capacities are exactly zero under amplitude encoding. Plot both, or state which one is shown. Background: [Parity: why only odd orders](../theory/characterization.md#parity-why-only-odd-orders) and the characterization [pitfalls](characterization.md#pitfalls).

## Example: refresh a design end to end

```bash
# 1. characterization figures, all variants
python plotting/plot_main.py --path data/final_reservoir_comparison/05_adding_mirror
python plotting/plot_main.py --path data/final_reservoir_comparison/05_adding_mirror --suffix _a10
python plotting/plot_main.py --path data/final_reservoir_comparison/05_adding_mirror --suffix _a10 --components Ex,Ey

# 2. raw sensors of the last run (local or Orion)
python plotting/plot_simulation.py data/final_reservoir_comparison/05_adding_mirror

# 3. force a recompute after changing a characterization method
python plotting/plot_main.py --path data/final_reservoir_comparison/05_adding_mirror --skip-cached
```

!!! note
    `--skip-cached` recomputes and overwrites only the caches of the suffix and component slice being plotted (before commit `e4b5a0f` it deleted the whole `stats_data/`).
