# Known issues: plotting

These problems were found while the plotting documentation was written (2026-10-28), **by reading the code only**. The items under [Fixed on 2026-10-29](#fixed-on-2026-10-29) were confirmed in the code and fixed; the rest are still unverified. The API pages mark the same spots.

## Probably wrong or missing output

| where | issue |
|---|---|
| `plot_main` summary | Volterra results match none of the detail keys and show no number. |
| [`plot_twotone_spectrum`](api/plotting/plot_twotone_spectrum.md) `line_powers` | The integration half-width is `max(2·bin, 0.25·Δf)`; the comment says "never wider than half the spacing", which needs `min`. With a short record (coarse bins) the windows of neighbouring lines can overlap and count the same power twice. |
| [`plot_pump_even_channel`](api/plotting/plot_pump_even_channel.md) | Without `--baseline`, the A = 0 level is the lowest drive's own value, so its depletion is exactly 0: `log(0)` enters the exponent fit and the A² reference is zero on a log axis. `--baseline` is effectively required. |
| [`plot_ampsweep_components`](api/plotting/plot_ampsweep_components.md) | If the signal never exceeds the pump floor, `argmax(sig > pump)` is 0 and the "signal overtakes the pump at A≈…" arrow points at the lowest drive. |
| [`plot_signalmod_sweep`](api/plotting/plot_signalmod_sweep.md) | The "normalised" added energy is divided by `max(max(added), 1)`; below 1 it is not normalised. |
| [`balance_block01_a50_100`](api/plotting/balance_block01_a50_100.md) | The chance line is drawn at 1/3 but labelled "chance (majority ~0.46)". |
| [`xor_encoding_02`](api/plotting/xor_encoding_02.md) | The PCA basis is fitted on all samples before the train/test split (an unsupervised leak; labels are not used). The sister script `xor_01_vs_05` standardises on training data only. |
| [`nn_ipc_1000`](api/plotting/nn_ipc_1000.md) | The NN baseline uses `dambre_ipc`'s own evenly spaced neuron subsample, while the physical devices are PCA-reduced (`_reduce_state`). *Inference:* the reductions differ, so the baseline and the devices may not be on equal footing. |
| `ipc_degree_field_vs_intensity`, `plot_kr_gr_spectra`, `xor_01_vs_05` | `COLORS` has two entries and the plot loop zips over it: a third `--paths` entry is silently not drawn (and in the last two not even computed). |
| [`plot_simulation`](api/plotting/plot_simulation.md) | With an empty suffix every npz is plotted, including suffixed runs, which appear as sensors named `<sensor>_<suffix>`. The population branch always reads `pop_monitor[_<suffix>].npz`, whatever the sensor is called. |
| [`plot_populations`](api/plotting/plot_populations.md), `plot_field_snapshots` | The output name appends the suffix without a separator (`pop_timeseriesv2.png`), while `plot_simulation`'s own figures use `_<suffix>`. |
| [`pick_snapshots`](api/plotting/plot_populations.md#pick_snapshots) | The n² picks start at the window start but need not reach its end (100 snapshots, n = 3: last pick is index 88). |

## Fixed text that can contradict the data

These titles and annotations are string constants. They were true for the run the script was written for and do not change with the input.

| script | fixed text |
|---|---|
| `plot_ipc_drive_comparison` | "Drive 50 beats drive 100 in both cavities…", "Over-driving saturates the nonlinear channels and leaves the linear one intact", "both MEEP" |
| `plot_encoding_parity` | "degree 1 = 4.00, the ceiling" |
| `plot_ipc_spectra` | suptitle "block_iso_gain/02 …", y label "median over 1000 probes", pump/signal markers at 0.45/0.55 |
| `dambre_ez_effect` | "Ex,Ey field is rank-limited to 23/24" |
| `plot_signalmod_sweep` | "gain falls 1.35 -> 1.0", "plateaus, then is lost in the noise" |
| `plot_pump_bleaching` | legend "amplitude 200" for both maps, "three pump settings" with two maps, 40–70 % "useful band" |
| `plot_ampsweep_in_vs_out` | y label "summed over 61 wavelengths" for any `--n-lam` |
| `plot_strip_spread` | "at 1.064 um"; guides drawn as 1 µm boxes and the source at x = −w/2 − 1, not read from the JSON |
| `plot_pumponly_inversion` | `FULL = 30`, `N_INDEX = 1.5`, `SIGNAL_START = 20` (design 02 values) |
| `plot_ampsweep_*`, `plot_pump_*`, `xor_encoding_02` | suptitles naming `block_iso_gain/02` |

## Portability and data access

- **Absolute paths.** `balance_*`, `dambre_*`, `harm_*`, `nn_ipc_1000` hard-code `REPO = /home/ziga/Nextcloud/…/gitcode` (they always write into the Nextcloud checkout). `ipc_degree_field_vs_intensity`, `plot_kr_gr_spectra`, `xor_01_vs_05` and several of the above default to `/home/ziga/Lips_project/reservoir_runs/…`; `plot_ampsweep_components`, `plot_ampsweep_polarizations`, `plot_pump_even_channel`, `balance_block01_a50_100` to `/home/ziga/Orion/resevoir/…`; `plot_signalmod_traces` to `/home/ziga/Lips/resevoir/…`. They only run on the workbox with those mounts.
- **No mirror fallback** in `plot_ipc_drive_comparison` (local repo only; the Nextcloud checkout normally has no datasets), `plot_twotone_spectrum` and `plot_strip_spread` (only `simulation_gpumeep/`, the former falling back to `simulation/`), or `plot_voltage_reservoir` (only `simulation/`).
- **Inputs nobody writes.** The N3 maps (`x`, `t`, `n3`) read by `plot_pump_bleaching` and `plot_pumponly_inversion` are not produced by any script in the repository.
- **`plot_voltage_reservoir` is legacy.** `class_voltage_reservoir.py` (`VoltageReservoir`) was deleted in commit `4d17990` (2026-07-28) and `scripts/run_voltage_reservoir.py` still imports it. Existing `voltage_reservoir.npz` files can be replotted; `data/1_2D_electrodes` keeps its npz in `simulation_gpu/`, which the script does not read.
- **`_reduce_state` exists three times** (`Validator`, `plot_ipc_by_drive`, `plot_ipc_drive_comparison`) and a `k = 40` variant `reduce_k` twice (`dambre_drive_sweep`, `dambre_ez_effect`). A change to the Validator's reduction does not reach the copies.

## Dead code and scratch files

- `plot_pump_bleaching --times` is parsed and never used.
- `plot_signalmod_sweep.power(band=True)` is never called; it uses `np.trapezoid` (NumPy ≥ 2.0).
- `dambre_drive_sweep.CMAP` has keys `"10 (meep)"`, `"10 (gpumeep)"` that no set uses.
- `plot_twotone_spectrum` creates `2 if not extra else 2` columns.
- `PlotSimulation.data_dir` is computed and never used.
- `m3_sum` / `m3_mix` (MODES m3) are computed by the Validator but no figure shows them.
- `plotting/test.py` is a scratch viewer (`plt.show()`), not a test.
- `balance_a10_50.py` lives in `plotting/` but draws no figure.

## Stale documentation in the code

- `plot_voltage_reservoir`: "five figures" (six plus one per monitor) and `opt_sensor.png` (monitor figures are named by key).
- `plot_population_snapshots`: the docstring documents an `npz_path` parameter that does not exist.
- `plot_pumponly_inversion`: the docstring mentions "the whole-block N(t) trace", which is not read; the printed exit value uses the last cell, which the plot comment says is always zero.
- `PlotMain`: "local → Orion fallback"; the Validator searches five roots (or `RESERVOIR_DATA_ROOTS`).

## Fixed on 2026-10-29

Confirmed in the code, fixed (commit `e4b5a0f`) and checked on synthetic data in a scratch directory.

| where | issue | fix |
|---|---|---|
| `plot_main_time` `run()` / `_data_dir()` | passed the design root as `data_dir`; the population and snapshot plotters expect the backend directory, so they always reported "no data — skipped" | `_data_dir()` returns the backend directory (`point_snap.npz`'s parent); `data ←` printed only for a mirror |
| `animate_field_snapshots` | `imshow(field.T, extent=[y0, y1, x0, x1])` with y on the horizontal axis | `extent=[x0, x1, y0, y1]`, x horizontal, y vertical, as the static grids |
| `plot_main` summary | no line for `n6_field` / `n6_intensity` | both listed |
| `plot_main` summary | a missing `n_eff` (`'?'` with `:.1f`) raised and skipped the page | `nan` default |
| `plot_main --skip-cached` | `rmtree(stats_data/)`: deleted every suffix and component variant | `Validator.refresh`: recomputes and overwrites only this run's caches |
