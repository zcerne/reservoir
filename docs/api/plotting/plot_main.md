# `plotting/plot_main.py`

The single entry point for the **characterization figures** of one reservoir design. It runs the [`Validator`](../characterization/class_reservoir_validator.md#validator) on the design's `datasets/*.npz` (or loads its cached `stats_data/`), then writes one figure per characterization method, the MODES spectra, the single-source sweep and a one-page text summary.

Its time-domain counterpart is [`plot_main_time.py`](plot_main_time.md); raw sensor output is plotted by [`plot_simulation.py`](plot_simulation.md).

## Command line

```text
python plotting/plot_main.py --path PATH [--fig-dir FIG_DIR]
       [--component COMPONENT] [--max-order MAX_ORDER]
       [--rel-thresh REL_THRESH] [--skip-cached] [--suffix SUFFIX]
```

| flag | default | meaning |
|---|---|---|
| `--path` | **required** | reservoir directory (has `simulation_data.json`) |
| `--fig-dir` | `<path>/figures` | output directory |
| `--component`, `--components` | `None` | restrict the analysis to a polarization subset, e.g. `Ey` or `Ex,Ey` (drops the pump-fed Ez channel). Figures and stats caches get a `_ExEy`-style tag |
| `--max-order` | `6` | n4 attribution depth: bins are labelled `a·f1 + b·f2` up to \|a\|+\|b\| ≤ this; lines beyond it go to "other" |
| `--rel-thresh` | `1e-9` | n4: spectral bins below this fraction of the total power count as numerical zero |
| `--skip-cached` | off | ignores this run's caches (`Validator.refresh`): every analysis is recomputed and its cache overwritten; caches of other suffixes and component slices stay |
| `--suffix` | `""` | dataset-variant suffix, e.g. `_a10`: every dataset resolves as `<stem><suffix>.npz` (`harmonics_a10.npz`, `ipc_a10.npz`, …) and figures/stats carry the same suffix |

Before commit `e4b5a0f`, `--skip-cached` ran `shutil.rmtree(<path>/stats_data)`, deleting the caches of every suffix and component variant.

**Inputs** (resolved per file by the Validator: local `datasets/` first, then the mirrors; see [data and designs](../../user-guide/data-and-designs.md#characterization-datasets-datasetsnpz); the datasets are written by the [generators](../data_gen/index.md)):

| dataset | used for |
|---|---|
| `superposition.npz` | n1, and the linear operator G for MODES (m1, m2) |
| `amp_sweep.npz` | n3 |
| `harmonics.npz` | n4 (also handed to the n4 plot for its raw-sweep panel) |
| `ipc.npz` | n2, n5, n6, n7 |
| `single_source_sweep.npz`, `single_source_sweep_meep.npz` | single-source sweep figure |

**Outputs** in `<fig-dir>`, with `S` = suffix + component tag and `<ds>` = the design directory name + `S`:

| file | written by | when |
|---|---|---|
| `m1_svd_capacity_<ds>.png` | `_plot_modes_svd` | `m1_bla` result exists |
| `m2_pca_spectrum_<ds>.png` | `_plot_modes_pca` | `m2_pca` result exists |
| `n1_superposition<S>_n1_field.png`, `…_n1_intensity.png` | [`plot_n1_superposition`](plot_function_n1_superposition.md) | per result key |
| `n2_linear_residual<S>_n2[_field|_intensity].png` | [`plot_n2_linear_residual`](plot_function_n2_linear_residual.md) | per result key |
| `n3_amplitude_dependance<S>_n3_field.png`, `…_n3_intensity.png` | [`plot_n3_amplitude_dependance`](plot_function_n3_amplitude_dependance.md) | per result key |
| `n4_harmonics_distortion<S>_n4_field.png`, `…_n4_intensity.png` | [`plot_n4_harmonics_distortion`](plot_function_n4_harmonics_distortion.md) | per result key |
| `n5_volterra_series<S>_n5[_field|_intensity].png` | [`plot_n5_volterra_series`](plot_function_n5_volterra_series.md) | per result key |
| `n6_dambre_ipc<S>_n6[_field|_intensity].png` | [`plot_n6_dambre_ipc`](plot_function_n6_dambre_ipc.md) | per result key |
| `n7_dimension_expansion<S>_n7[_field|_intensity].png` | [`plot_n7_dimension_expansion`](plot_function_n7_dimension_expansion.md) | per result key |
| `single_source_sweep<S>_sweep.png`, `…_sweep_meep.png` | [`plot_single_source_amplitude_sweep`](plot_single_source_sweep.md) | dataset exists |
| `summary_<ds>.png` | `_plot_summary` | always (if any result) |

The Validator also writes its stats caches to `<path>/stats_data/` (not to `--fig-dir`).

```bash
python plotting/plot_main.py --path data/lasing_testing/02_adding_pump
python plotting/plot_main.py --path data/lasing_testing/02_adding_pump --skip-cached
python plotting/plot_main.py --path data/final_reservoir_comparison/05_adding_mirror --suffix _a10 --component Ex,Ey
```

![Summary page](img/summary_04_adding_LC.png)

*Example `summary_<ds>.png` of `data/lasing_testing/04_adding_LC` (2026-07-29, before n6 reported field and intensity separately).*

## Flow

```mermaid
flowchart TD
  A["PlotMain(path, ...)"] --> B["Validator(path, component, max_order, rel_thresh, suffix)"]
  B --> R{"--skip-cached?"}
  R -- yes --> D["validator.refresh = True"] --> V
  R -- no --> V["validator.run_all()"]
  V --> E{"results empty?"}
  E -- yes --> X["print, return []"]
  E -- no --> M["MODES: m1 SVD, m2 PCA"]
  M --> N["n1..n7: one figure per result key"]
  N --> S["single_source_sweep[_meep].npz"]
  S --> SUM["summary figure"]
```

## Classes

### `PlotMain`

```python
PlotMain(reservoir_path: str, fig_dir: str | None = None,
         skip_cached: bool = False, component: str | None = None,
         max_order: int = 6, rel_thresh: float = 1e-9,
         suffix: str = "")
```

Discovers the datasets, runs the Validator and plots every available result.

| name | type | default | meaning |
|---|---|---|---|
| `reservoir_path` | `str` | **required** | design directory |
| `fig_dir` | `str | None` | `None` | output directory; `None` means `<reservoir_path>/figures` |
| `skip_cached` | `bool` | `False` | delete `stats_data/` before running |
| `component` | `str | None` | `None` | polarization subset, passed to the Validator |
| `max_order` | `int` | `6` | n4 attribution depth, passed to the Validator |
| `rel_thresh` | `float` | `1e-9` | n4 numerical-zero threshold, passed to the Validator |
| `suffix` | `str` | `""` | dataset-variant suffix |

Attributes: `path`, `fig_dir` (`Path`), `skip_cached`, `suffix` (the dataset suffix **plus** `validator.comp_tag`), `validator` (the [`Validator`](../characterization/class_reservoir_validator.md#validator)), `saved` (list of written paths).

Constructing a `PlotMain` already constructs the Validator, which resolves the datasets directory (and may probe the mirror mounts).

#### `run`

```python
pm.run() -> list[Path]
```

Creates `fig_dir`, runs the characterization and writes every figure listed above. Each n-figure and the summary is wrapped in `try/except`: a failure prints `[plot_main] <tag> FAILED: <error>` and the loop continues. Returns the list of written figures (`self.saved`).

The n4 plots get `data=validator._load("harmonics.npz")` (with the suffix and component slice applied), which adds the raw-sweep panel.

## Internal helpers

| helper | what it does |
|---|---|
| `_plot_modes_svd(ds_tag)` | `m1_bla`: semilog of \|s_i\|²/\|s_1\|² (uses `power`, else `s²`), vertical line at `n_eff` with rank and condition number; y range `[1e-30, 2]` |
| `_plot_modes_pca(ds_tag)` | `m2_pca`: semilog of `explained_var_ratio`, line at `n_eff`, `expansion_ratio` in the legend; y range `[1e-30, 1]` |
| `_plot_summary(ds_tag)` | text-only page: path, datasets directory, one verdict line per result (`LINEAR`/`NONLINEAR` plus the first available of violation, 1−R², max drift, THD/IMD, IPC, expansion, plateau R²), then the MODES and PCA lines |
| `_dataset_tag()` | last component of the datasets path with `/datasets` removed (normally the design directory name, also when the data come from a mirror), plus `self.suffix` |

## Gotchas

- The MODES plots are not inside `try/except`; an exception there stops `run()`.
- The summary lists `n6`, `n6_field` and `n6_intensity` (the last two were missing before `e4b5a0f`, so complex IPC data had no summary line).
- Volterra results carry none of the keys the summary looks for, so their summary line has no number.
- A missing `n_eff` / `expansion_ratio` prints `nan` (it used to raise and skip the whole summary).
- `m3_sum`/`m3_mix` (MODES m3) are computed by the Validator but not plotted.
- The class docstring says "local → Orion fallback". The fallback is in the Validator and covers every root in `Validator.DATA_ROOTS` and `FLAT_DATA_ROOTS`, or `RESERVOIR_DATA_ROOTS`.
- The Nextcloud checkout versions only `simulation_data.json`; the datasets normally come from a mirror, while figures are written to the local `--path`. See [figures guide](../../user-guide/figures.md#where-figures-go).
