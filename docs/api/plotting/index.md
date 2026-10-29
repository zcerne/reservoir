# Plotting scripts

`plotting/` holds 46 files: three drivers that plot a whole design, the figure functions they call, and about thirty one-off analysis scripts, each of which made one figure for one study. Every script uses the matplotlib `Agg` backend (except [`test.py`](test.md)) and writes PNG files; the analysis scripts also write a PDF next to the PNG, and some write a JSON or `stats_*.npz` with the numbers behind the figure.

How to run them, where the figures go and the shared conventions: [Regenerating figures](../../user-guide/figures.md). Problems found while writing these pages: [Known issues (plotting)](../../known-issues-plotting.md).

!!! note "Hard-coded paths"
    Many one-off scripts have absolute default paths on the workbox (`/home/ziga/Orion/resevoir/…`, `/home/ziga/Lips_project/reservoir_runs/…`, `/home/ziga/Nextcloud/…/gitcode`) and fixed titles naming the design they were written for. The tables mark these as **fixed inputs**.

## Drivers

| script | figures | inputs | notes |
|---|---|---|---|
| [`plot_main.py`](plot_main.md) | `m1_svd_capacity_<ds>`, `m2_pca_spectrum_<ds>`, `n1_…`–`n7_…` per readout, `single_source_sweep…`, `summary_<ds>` | `datasets/{superposition,amp_sweep,harmonics,ipc,single_source_sweep[_meep]}<suffix>.npz` via the Validator (local or mirror) | the n4, n6 and sweep figures are embedded in the vault note "Recap - 30-7-2026"; "Nonlinear frequencies" recommends `--components Ex,Ey` |
| [`plot_main_time.py`](plot_main_time.md) | `output_over_time`, `pop_timeseries`, `pop_snapshots_N3`, `field_snapshots_<monitor>_<comp>` | `point_snap.npz`, `pop_monitor.npz`, snapshot monitors; `simulation_data.json` | memory designs (`data/memory_testing/`) |
| [`plot_simulation.py`](plot_simulation.md) | `<sensor>_spectrum_<backend>`, `<sensor>_flux_<backend>`, `<sensor>_farfield_<backend>`, population and snapshot grids | every sensor npz in `simulation*/`, local or `~/Orion/resevoir` | raw run output |

## Figure functions and shared helpers

| module | figure | input | called by |
|---|---|---|---|
| [`plot_populations.py`](plot_populations.md) | `pop_timeseries`, `pop_snapshots_<level>`; helpers `sim_dir`, `sensor_npz`, `pick_snapshots`, `grid_figure` | `pop_monitor[_<suffix>].npz` | drivers, snapshot plotters; also a CLI |
| [`plot_field_snapshots.py`](plot_field_snapshots.md) | `field_snapshots_<monitor>[_<comp>]` | 2Dsnap npz or `snap_E` of a population monitor | drivers; also a CLI |
| [`animate_field_snapshots.py`](animate_field_snapshots.md) | `field_movie_<monitor>….mp4/.gif` | same as above | CLI |
| [`plot_output_over_time.py`](plot_output_over_time.md) | `output_over_time` | `point_snap.npz`, `simulation_data.json` | `plot_main_time`; also a CLI |
| [`plot_function_n1_superposition.py`](plot_function_n1_superposition.md) | `n1_superposition<S>` | n1 result | `plot_main` |
| [`plot_function_n2_linear_residual.py`](plot_function_n2_linear_residual.md) | `n2_linear_residual<S>` | n2 result | `plot_main` |
| [`plot_function_n3_amplitude_dependance.py`](plot_function_n3_amplitude_dependance.md) | `n3_amplitude_dependance<S>` | n3 result | `plot_main` |
| [`plot_function_n4_harmonics_distortion.py`](plot_function_n4_harmonics_distortion.md) | `n4_harmonics_distortion<S>` | n4 result (+ harmonics dataset) | `plot_main` |
| [`plot_function_n5_volterra_series.py`](plot_function_n5_volterra_series.md) | `n5_volterra_series<S>` | n5 result | `plot_main` |
| [`plot_function_n6_dambre_ipc.py`](plot_function_n6_dambre_ipc.md) | `n6_dambre_ipc<S>` | n6 result | `plot_main`, `plot_ipc_by_drive`, `nn_ipc_1000` |
| [`plot_function_n7_dimension_expansion.py`](plot_function_n7_dimension_expansion.md) | `n7_dimension_expansion<S>` | n7 result | `plot_main` |
| [`plot_single_source_sweep.py`](plot_single_source_sweep.md) | `single_source_sweep<S>` | `single_source_sweep[_meep].npz` | `plot_main` |

## IPC, capacity and tasks

| script | figure | inputs | notes |
|---|---|---|---|
| [`plot_ipc_by_drive.py`](plot_ipc_by_drive.md) | `n6_dambre_ipc_4src_a<drive>_n6_{field,intensity}` | `<path>/datasets/ipc_4src_a<drive>.npz` | default path `res_iso_gain/05`; provides `_reduce_state` |
| [`plot_ipc_drive_comparison.py`](plot_ipc_drive_comparison.md) | `ipc_50_vs_100`, `ipc_05_vs_05b_50_vs_100`, `ipc_linear_vs_nonlinear_50_vs_100` | **fixed:** 05 and 05b `ipc_4src_a{50,100}.npz` in the local repo | titles state conclusions as fixed text |
| [`ipc_degree_field_vs_intensity.py`](ipc_degree_field_vs_intensity.md) | `ipc_degree_field_vs_intensity` (+ pdf, json) | `--paths` (default: lips 01 block, 05 cavity) | two designs max |
| [`plot_ipc_spectra.py`](plot_ipc_spectra.md) | `ipc_spectra_a100_vs_a20` (+ pdf) | `--sets label=npz` (comb n2f readout) | title fixed to block_iso_gain/02 |
| [`plot_ipc_summed_intensity.py`](plot_ipc_summed_intensity.md) | `ipc_summed_intensity` (+ pdf) | `--sets label=npz` | wavelength-summed readout |
| [`plot_encoding_parity.py`](plot_encoding_parity.md) | `encoding_parity` (+ pdf) | `--amp`, `--int` npz | amplitude vs intensity encoding |
| [`plot_kr_gr_spectra.py`](plot_kr_gr_spectra.md) | `kr_gr_spectra_01_vs_05` (+ pdf, `stats_*.npz`) | `ipc_4src_a<drive>.npz`, `gr_4src_a<drive>.npz` | kernel / generalisation rank |
| [`dambre_drive_sweep.py`](dambre_drive_sweep.md) | `dambre_drive_sweep`, `stats_dambre_drive_sweep.npz` | **fixed:** iso 05 a10/50/100, LC 05b a50/100 | embedded in "Recap - 30-7-2026" |
| [`dambre_ez_effect.py`](dambre_ez_effect.md) | `dambre_ez_effect`, `stats_dambre_ez_effect.npz` | **fixed:** iso 05, LC 05b `ipc_4src_a50.npz` | embedded in "Recap - 30-7-2026" |
| [`nn_ipc_1000.py`](nn_ipc_1000.md) | `n6_dambre_ipc_nn1000_field` | none (random-sigmoid NN, generated) | NN baseline |
| [`xor_01_vs_05.py`](xor_01_vs_05.md) | `xor_01_vs_05` (+ pdf, json) | `ipc_4src_a<drive>.npz` per `--paths` | provides `ridge_accuracy`, `labels` |
| [`xor_encoding_02.py`](xor_encoding_02.md) | `xor_encoding_02` (+ pdf) | `--npz` | PCA channels |
| [`balance_a10_50.py`](balance_a10_50.md) | none (table + `stats_balance_a10_50.npz`) | **fixed:** iso 05, LC 05b `balance_scale*_a10_50.npz` | no figure |
| [`balance_block01_a50_100.py`](balance_block01_a50_100.md) | `balance_block01_a50_100`, `stats_balance_block01_a50_100.npz` | **fixed:** Orion block 01 `balance_scale_4src_a50_100.npz` | |

## Harmonics and intermodulation

| script | figure | inputs | notes |
|---|---|---|---|
| [`harm_drive_sweep.py`](harm_drive_sweep.md) | `harm_drive_sweep`, `stats_harm_drive_sweep.npz` | **fixed:** block 01, iso 05, LC 05b `harmonics*.npz` | embedded in "Recap - 30-7-2026" |
| [`harm_sensors_05b.py`](harm_sensors_05b.md) | `harm_sensors_05b` | **fixed:** LC 05b `harmonics_a50.npz` | n2f vs monitor_2; embedded in "Recap - 30-7-2026" |
| [`plot_sweep64_harmonics.py`](plot_sweep64_harmonics.md) | `<out.png>` (positional) | `datasets/harmonics.npz`, `simulation_data.json` | Nd:YAG 64-pair sweeps; `design01c_sweep64/figures/sweep64_harmonics.png` is embedded in "RC - My Notes" |
| [`plot_twotone_spectrum.py`](plot_twotone_spectrum.md) | `<out.png>` (positional) | `snap_point[_p<peak>].npz`, `simulation_data.json` | Nd:YAG two-tone IMD |

## Amplitude sweeps, pump and populations (block_iso_gain/02)

| script | figure | inputs | notes |
|---|---|---|---|
| [`plot_ampsweep_components.py`](plot_ampsweep_components.md) | `ampsweep_components_02` (+ pdf) | `datasets/<stem>.npz` or its parts | default path on Orion |
| [`plot_ampsweep_in_vs_out.py`](plot_ampsweep_in_vs_out.md) | `ampsweep_in_vs_out_02` (+ pdf) | `--sweep` npz | n2f or monitor_2 |
| [`plot_ampsweep_polarizations.py`](plot_ampsweep_polarizations.md) | `ampsweep_polarizations_02` (+ pdf) | sweep parts, optional baseline | both lines, parity slopes |
| [`plot_pump_even_channel.py`](plot_pump_even_channel.md) | `pump_even_channel_02` (+ pdf) | sweep parts, `--baseline` | pump as even-order channel |
| [`plot_pump_depletion_sensors.py`](plot_pump_depletion_sensors.md) | `pump_depletion_sensors_02` (+ pdf) | `--sweep`, two baselines | far field vs in-cell |
| [`plot_pump_bleaching.py`](plot_pump_bleaching.md) | `pump_bleaching_02` (+ pdf) | N3 maps (`x`, `t`, `n3`) | inputs not written by any repo script |
| [`plot_pumponly_inversion.py`](plot_pumponly_inversion.md) | `pumponly_inversion_02` (+ pdf) | N3 map | inputs not written by any repo script |

## Nd:YAG signal modulation

| script | figure | inputs | notes |
|---|---|---|---|
| [`plot_signalmod_levels.py`](plot_signalmod_levels.md) | `<out.png>` (positional) | `pop_monitor_a<amp>.npz` | four-level populations |
| [`plot_signalmod_traces.py`](plot_signalmod_traces.md) | `traces_3amp.png` (default) | `snap_point_a{1,22,46}.npz` | fixed drives |
| [`plot_signalmod_sweep.py`](plot_signalmod_sweep.md) | `<out.png>` (positional) | `monitor_{1,2}_a<amp>.npz` | gain saturation |
| [`plot_strip_spread.py`](plot_strip_spread.md) | `<out.png>` (positional) | `field_map[_<suffix>].npz`, `simulation_data.json` | called by `scripts/slurm_sigmod03b_spread_lips.sh`; `strip_spread*.png` of design01d/03b embedded in "RC - My Notes" |

## Legacy and scratch

| script | figure | inputs | notes |
|---|---|---|---|
| [`plot_voltage_reservoir.py`](plot_voltage_reservoir.md) | `potential`, `E_vectors`, `E_amplitude`, `E_angle`, `director_field`, one per DFT monitor | `simulation/voltage_reservoir.npz` | producer class deleted 2026-07-28; replot only |
| [`test.py`](test.md) | interactive window | one fixed n2f npz | scratch, not a test |

## Import graph

```mermaid
flowchart LR
  PM[plot_main] --> F1[plot_function_n1..n7]
  PM --> SS[plot_single_source_sweep]
  PM --> VAL[(characterization.Validator)]
  PMT[plot_main_time] --> OOT[plot_output_over_time]
  PMT --> POP[plot_populations]
  PMT --> FS[plot_field_snapshots]
  PMT --> VAL
  OOT --> VAL
  OOT --> SYM[(symbols_source)]
  PS[plot_simulation] --> POP
  PS --> FS
  FS --> POP
  AN[animate_field_snapshots] --> POP
  AN --> FS
  IBD[plot_ipc_by_drive] --> F1
  IBD --> N6[(characterization.n6_dambre)]
  IDF[ipc_degree_field_vs_intensity] --> IBD
  ISI[plot_ipc_summed_intensity] --> IBD
  EP[plot_encoding_parity] --> IBD
  NN[nn_ipc_1000] --> F1
  XE[xor_encoding_02] --> X[xor_01_vs_05]
```

Every IPC script calls [`n6_dambre.dambre_ipc`](../characterization/n6_dambre.md#dambre_ipc); the harmonics scripts call [`n4_harmonics_distortion.harmonic_specter`](../characterization/n4_harmonics_distortion.md#harmonic_specter); the balance scripts call [`train_balance_scale_readout`](../scripts/train_balance_scale_readout.md).
