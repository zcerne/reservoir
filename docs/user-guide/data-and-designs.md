# Data and designs

Every file format the core code reads or writes: the design folder, the SimpleSim outputs the reservoir code reads back, the characterization datasets, the T-matrix files, the NN training folders and the optimisation histories. All shapes are as written by the code; where a stored example was inspected, its actual shape is quoted.

!!! note "Units"
    MEEP units with $a$ = 1 µm: lengths in µm, wavelengths `lam` in µm, frequency $f = 1/\lambda$, time in units of $a/c$ = 3.336 fs ("t.u."). Source and drive amplitudes are dimensionless MEEP amplitudes (the scale of the field the source injects); "drive 70" means amplitude 70 per strip. Fields in npz files are complex DFT amplitudes in MEEP units.

## The `data/` tree

`data/` is gitignored except for the folder tree, every `simulation_data.json`, `.gitkeep` files and `data/GENERATED.md` (see `.gitignore`). The heavy files (LC caches, monitor npz, datasets) are produced on Orion/smaug (`/home/cernez/resevoir/data/...`) or lips (`/project/cerneziga/...`) and the assembled datasets and figures are mirrored into the Nextcloud tree for reading. `data/GENERATED.md` is a manifest of what existed on Orion when it was last scanned (written by `scripts/sync_data_structure.py`).

| folder | content |
|---|---|
| `reservoir_clasifications/` | the July 2026 characterization slots: `01_2D_director`, `02_2D_Q_tensor`, `03_3D_director`, `04_3D_Qtensor`, NN references `05`–`11`, STED dye designs `12`–`17`, `18_pop_test`, `19_nonlinear_NN_Balance`, test designs |
| `reservoir_types/` | one most-analysed representative per reservoir type: `block_iso_gain`, `block_lc_gain`, `block_qtensor`, `res_iso_gain`, `res_iso_absorber`, `res_lc_gain`, `res_sigmoid_gate`, `nn_reference`, plus comparison figures and `stats_*.npz` |
| `lasing_testing/` | dye-gain ladder `01_basic_test` … `05b_LC_patches`, cavity and threshold sweeps |
| `final_reservoir_comparison/` | `02_2D_Q_tensor`, `03b_isotropic_ds`, `04_adding_LC`, `05_adding_mirror`, `06_random_NN`, `memory_testing` |
| `signal_modulation/` | the Nd:YAG saturable-gain line (2026-09): `design01*`, `design03*`, `design04*`, `05*`, production `05d_ampsweep`, `06_recurrent_R01` |
| `frequency_modulation/` | `01_4tone_comb`: inputs on four wavelengths |
| `memory_testing/` | `mem_*` symbol-drive runs and `decay*` echo runs, `memory_curve.json` |
| `twoelectrode/` | the two-electrode optimisation runs (`opt_history.npz` / `discrete_history.npz`) |
| `source_mnist/`, `source_mnist_run/` | 3D reservoir with a 14 × 14 source grid; MEEP T-matrix basis and a GPUmeep direct run |
| `NN_data/` | `model_data.json` configs and trained models for `fun_training.py` and the MNIST classifiers |
| `mirrors/`, `mirrors_sym/` | cavity designs for `class_cavity_T.py` (with `lc_only/`) |
| `1_2D_electrodes/`, `2_2D_electrodes/`, `3_3D_cube_mnist/` | legacy voltage-reservoir designs |

Dataset file names carry the drive in a suffix: `_a1/_a10/_a50/_a100` = drive amplitude, `_4src` = generated on a four-strip variant (memory note `project_reservoir_types_layout`).

## The design folder

```
<design>/
├── simulation_data.json            # the design (tracked in git)
├── simulation/
│   └── lc_fields_<key>[_<dsfx>].npz   # LC cache from relax (+ .confighash sidecar)
├── simulation_<backend>/            # FDTD outputs, backend = meep | gpumeep
│   ├── <monitor>[_<suffix>].npz
│   └── <n2f monitor>_n2f_eq[_<suffix>].npz   # gpumeep near2far only
├── simulation_<backend>_empty/      # run.py --empty reference
├── figures/
├── results/<time>_<label>/          # SimpleSim common results format
└── datasets/
    ├── <name>.npz                   # assembled dataset
    └── <name>.npz.parts/part_000000.npz …
```

The LC cache, the monitor npz files and the results folders follow SimpleSim's conventions (see the SimpleSim documentation: JSON reference, results format). The suffix in `simulation_<backend>/` is `--suffix` for `run.py` runs and `$SIMPLESIM_SCRATCH_TAG` (default `fwd`) for dataset forwards.

### `simulation_data.json`

A SimpleSim design: top-level run settings plus one object per key, laid out left to right along x in `object_order`. The full key list is in the SimpleSim JSON reference. Keys that matter to the reservoir code:

**Top level**

| key | meaning | read by |
|---|---|---|
| `resolution` | FDTD points per µm | SimpleSim |
| `dimention` / `dimension` | 2 or 3; `dimention` is a historical typo that SimpleSim still accepts (`dimension` wins if both) | SimpleSim |
| `cell_size_y`, `cell_size_z` | transverse cell size (µm) | SimpleSim |
| `pml_size`, `periodic`, `background_index`, `courant` | | SimpleSim |
| `run_until`, `dft_t_start`, `dft_t_end`, `source_off_decay` | run length and DFT window (t.u.) | SimpleSim |
| `fp` | `"fp64"` / `"fp32"` | SimpleSim |
| `solver` | `"meep"` or `"gpumeep"` | [`open_reservoir`](../api/data_gen/gen_common.md#open_reservoir) (overridden by `RESERVOIR_SOLVER`); **not** read by SimpleSim or `run.py`, which read `backend` |
| `sweep_sources` | list of source keys; each is one input channel with a scalar amplitude | [`open_reservoir`](../api/data_gen/gen_common.md#open_reservoir) |
| `object_order` | build order | SimpleSim |
| `_comment` | free-text provenance (any object may carry one) | humans |

**Objects** (`class`):

| class | keys used in this repo |
|---|---|
| `guide` | `index`, `sizes: [sx, sy(, sz)]` |
| `reservoir` (SimpleSim LC block alias) | `sizes`, `resolution`, LC keys (`n_o`, `n_e`, anchoring `face_phi`/`face_theta`, elastic constants, `lc_param`), or `isotropic: true` + `n`; optional `sted` gain block |
| `mirror` | `n1`, `n2`, `lam`, `reflectivity` (DBR mirror) |
| `source` | `position: {on_object, position, size, y}`, `amplitude` (scalar = one source; list = one strip per entry), `component`, `source_type` (`continuous`, `pulsed`, `gaussian`, …, `symbols`), `lam`, `dlam` |
| `monitor` | `type` (`1Ddft`, `2Ddft`, `near2far`, `population`, `0Dsnap`, `1Dsnap`, `flux`, …), `on_object`, `position`, `lam_range`, `n_lam`; near2far: `center`, `size`, `n_points`, `lam`; population: `snap_interval` |

The `sted` gain block (SimpleSim `gain_medium.py`, a 4-level MEEP `MultilevelAtom`; levels 1 ground, 2 lower laser, 3 upper laser, 4 pump band):

| key | meaning |
|---|---|
| `enabled` | default true |
| `lbdA`, `gammaA` | pump absorption line 1 → 4 (µm) and width |
| `lbdE`, `gammaE` | emission line 3 → 2 and width |
| `SGMA` | coupling strength σ |
| `N1_0`, `N3_0` | initial populations (`initial_populations = [N1_0, 0, N3_0, 0]`) |
| `rate_43`, `rate_21` | fast decays (defaults 10, 100) |
| `rate_32` | non-radiative 3 → 2 (excited-state lifetime); default 0 = frozen upper level |

Example, the production design `signal_modulation/05d_ampsweep` (Nd:YAG-like gain, Nextcloud copy):

```json
{
 "resolution": 25, "dimention": 2, "cell_size_y": 14.0, "pml_size": 2.0,
 "background_index": 1.77, "run_until": 6000.0,
 "dft_t_start": 3000.0, "dft_t_end": 6000.0, "solver": "gpumeep",
 "object_order": ["guide_1", "crystal", "guide_2", "source_1", "source_2",
                  "source_3", "source_4", "source_pump", "monitor_1", "monitor_2",
                  "field_map", "pop_monitor", "snap_point"],
 "crystal": {"class": "reservoir", "isotropic": true, "n": 1.82, "sizes": [60.0, 10.0],
             "resolution": 10,
             "sted": {"enabled": true, "lbdA": 0.808, "gammaA": 0.0015, "lbdE": 1.064,
                      "gammaE": 0.00053, "SGMA": 1.86e-05, "N1_0": 0.0, "N3_0": 30.0,
                      "rate_43": 10.0, "rate_21": 100.0}},
 "source_1": {"class": "source", "position": {"on_object": "guide_1", "position": "left",
              "size": [0.0, 2.0, 0.0], "y": -3.75},
              "amplitude": 1.0, "component": "Ey", "source_type": "continuous", "lam": 1.064},
 "sweep_sources": ["source_1", "source_2", "source_3", "source_4"],
 "source_pump": {"class": "source", "position": {"on_object": "crystal", "position": "center",
                 "y": "top", "normal": "y", "size": [60.0, 0.0, 0.0]},
                 "amplitude": 100.0, "component": "Ez", "source_type": "continuous", "lam": 0.808},
 "monitor_2": {"class": "monitor", "type": "1Ddft", "on_object": "guide_2",
               "position": {"position": "center", "size": 10.0},
               "lam_range": [0.95, 1.2], "n_lam": 61}
}
```

(abridged: `guide_1`, `guide_2`, `source_2..4`, `monitor_1`, `field_map`, `pop_monitor`, `snap_point` omitted). Four 2-µm Ey input strips at y = ±1.25, ±3.75 µm, a 60 µm gain crystal, an 808 nm pump from above, and a 61-bin DFT line over 0.95–1.2 µm behind the crystal.

!!! warning "05d window"
    The vault notes give the 05d production window as run 9000 / DFT 6000–9000 (RC Chat Notes, 2026-09-15; the figure title of `05d_ampsweep/figures/ampsweep05d_results.png` says "window 6000-9000"). The Nextcloud JSON says `run_until 6000`, DFT 3000–6000. The lips copy that produced the datasets may differ; check before re-running.

## SimpleSim outputs read by the reservoir code

| file | keys (shapes) | read by |
|---|---|---|
| `simulation_<b>/monitor_2_<tag>.npz` (1Ddft) | `freqs` (n_lam,), `Ex`, `Ey`, `Ez` (n_lam, n_y) complex, `x`, `y`, `z`, `region_center`, `region_size` | `open_reservoir` readout, `m2_*` extras |
| `simulation_<b>/<n2f>_<tag>.npz` (near2far) | `EH` (nx, ny, 6) or (n_lam, nx, ny, 6) complex [Ex, Ey, Ez, Hx, Hy, Hz], `E2`, `x`, `y`, `lam` (+ `freqs`, `lams`) | `open_reservoir` with `--out_sensor` |
| `simulation_<b>/<n2f>_n2f_eq_<tag>.npz` (gpumeep) | equivalence currents: `x_line`, `ys`, `wy`, `ys_ez`, `wy_ez`, `freqs`, `dx`, `Ey_re/im`, `Hz_lo_re/im`, `Hz_hi_re/im`, `Ez_re/im`, `Hy_lo_re/im`, `Hy_hi_re/im` | `eq_*` extras |
| `simulation_<b>/pop_monitor_<tag>.npz` (gpumeep only; MEEP writes none) | `t`, `N`, `levels` (+ `snap_t`, `snap_N`, `snap_E`, …) | `pop_*` extras |
| `simulation_<b>/line_snap_<tag>.npz` (1Dsnap) | `t`, `Ex`, `Ey`, `Ez` (n_t, n_y) | `ls_*` extras |
| `simulation_meep/point_snap.npz` (0Dsnap) | `t`, `Ey` (n_t, 1) … | `echo_energies.py`, `memory_curve.py` |

## Characterization datasets (`datasets/*.npz`)

Common to every generator in `data_gen/`:

- **parts** `<name>.npz.parts/part_{K:06d}.npz`: `idx` (int), `output` (F,) complex, the generator's per-item keys, and the extras;
- **`outputs`** is always the raw complex field unless the dataset was assembled with `--readout intensity` (then real $|E|^2$);
- **`components`** (n_c,) and **`out_sensor`** describe the readout. The output vector is component-major (`n_c` equal blocks). For the `monitor_2` readout each block is the raveled `(n_lam, n_y)` DFT array; for a near2far readout each block is the far screen's last column (or the whole map with `--full_sensor`) for each selected wavelength.

| dataset (default name) | generator | keys |
|---|---|---|
| `ipc.npz` | [`generate_ipc_data.py`](../api/data_gen/generate_ipc_data.md) | `inputs` (M, n) $u\in[-1,1]$, `outputs`, `scale`, `offset`, `readout`, `encode`, `components`, `out_sensor`, extras |
| `gr.npz` | [`generate_gr_data.py`](../api/data_gen/generate_gr_data.md) | `inputs`, `outputs`, `base_id`, `rep_id`, `sigma`, `n_base`, `n_rep`, `scale`, `readout`, `components`, `out_sensor`, extras |
| `amp_sweep.npz` | [`generate_amplitude_sweep_data.py`](../api/data_gen/generate_amplitude_sweep_data.md) | `inputs`, `outputs`, `level_id`, `levels`, `out_sensor`, `components`, extras |
| `superposition.npz` | [`generate_superposition_data.py`](../api/data_gen/generate_superposition_data.md) | `E1`, `E2`, `alpha`, `beta`, `out1`, `out2`, `out_combo`, `components`, `out_sensor`, extras |
| `harmonics.npz` | [`generate_harmonics_data.py`](../api/data_gen/generate_harmonics_data.md) | `outputs`, `inputs` (complex), `t`, `tones`, `amps`, `components`, `out_sensor`, extras |
| `balance_scale.npz` | [`generate_balance_scale_data.py`](../api/data_gen/generate_balance_scale_data.md) | `inputs`, `amplitudes`, `labels`, `outputs`, `components`, `class_names`, `sensor_shape`, `amp_range`, extras |
| NN references | [`generate_nn_reference.py`](../api/data_gen/generate_nn_reference.md) | same names, `outputs` real (hidden state), `components = "hidden"` |

**Extras** (with `--extras`, the default; see [`_load_extras`](../api/data_gen/gen_common.md#_load_extras)): `m2_*` per-sample monitor_2 spectra (all wavelengths, all components), `eq_*` near2far equivalence currents, `pop_*` population traces, `ls_*` line time records. Identical arrays (geometry, frequency axes) are stored once; per-sample arrays get a leading sample axis.

Example, `data/lasing_testing/05b_LC_patches/datasets/ipc_4src_a50.npz` (inspected header):

| key | shape | dtype |
|---|---|---|
| `inputs` | (400, 4) | float64 |
| `outputs` | (400, 600) | complex128 (3 components × 200 far-screen points) |
| `scale` | () | 50.0 |
| `readout`, `out_sensor` | () | `field`, `n2f_map` |
| `components` | (3,) | `Ex Ey Ez` |
| `m2_Ex`, `m2_Ey`, `m2_Ez` | (400, 61, 402) | complex128 |
| `m2_freqs` | (61,) | 1.667 … 2.5 (λ 0.6 → 0.4 µm) |
| `eq_Ey_re`, `eq_Hz_lo_re`, … | (400, 1, 322) | float64 |
| `eq_freqs` | (1,) | 1.818 (λ 0.55) |
| `eq_ys`, `eq_wy`, `eq_dx`, `eq_x_line` | shared | |

The oldest sets (e.g. `reservoir_clasifications/01_2D_director/datasets/ipc.npz`: `inputs` (200, 4), `outputs` (200, 802), `readout`, `components`) predate the extras and the `scale`/`out_sensor` keys.

## T-matrix files (`simulation_T/`)

Written by the removed `class_simulation_T.py` (one MEEP run per input strip); read by `fun_training.py`, `analysis_T/*`.

| file | keys |
|---|---|
| `basis_<i>.npz` | `Ey`, `Ex`, `Ez` (N_y_total,) complex: monitor_2 field for unit amplitude on strip $i$ only; `basis_idx`, `n_total` |
| `T_matrix.npz` | `T_Ey`, `T_Ex`, `T_Ez` (N_y_total, N_strips) complex; `n_complete`, `n_total` (int); `use_cw` (bool); `run_until` (float) |
| `T_prediction.npz` | written by [`save_T_prediction.py`](../api/analysis_T/save_T_prediction.md) |

`data/source_mnist/simulation_T/T_matrix.npz`: `T_*` (101520, 196) with 101520 = 282 × 360 (the 3D yz detector plane), `n_complete = n_total = 196`, `use_cw = False`, `run_until = 300`. Readers divide $T$ by `run_until` when `use_cw` is false (the time-domain DFT accumulates the steady field times the run length).

## NN training folders (`data/NN_data/<run>/`)

| file | content |
|---|---|
| `model_data.json` | training config, keys in [`fun_training.py`](../api/root/fun_training.md#inputs) |
| `model.pt` | `DenseNN` state dict |
| `model_history.json` | `train_loss`, `val_loss`, `val_acc` per epoch |
| `data_split.npz` | `X_tr`, `X_te`, `y_tr`, `y_te` (e.g. MNIST: (56000, 196) / (14000, 196) float32) |

Example `data/NN_data/2_T_model_mnist/model_data.json`:

```json
{"dataset": "mnist", "layer_sizes": [196, 128, 64, 10], "activation": "linear",
 "dropout": 0.0, "batch_norm": false, "epochs": 30, "lr": 0.001, "batch_size": 128,
 "weight_decay": 0.0001, "val_split": 0.1, "test_split": 0.2,
 "T_matrix_source": "data/source_mnist",
 "pixel_sampling": "structural", "pixel_sampling_seed": 42}
```

The legacy electrode datasets (`3_electrodes_iris/iris_dataset.npz`, `4_electrodes_wine/wine_dataset.npz`, `5_electrodes_synthetic/synthetic_dataset.npz`) hold `X`, `X_norm`, `V`, `I_out`, `y`, `labels`, `label_names` (see [`generate_iris_data.py`](../api/data_gen/generate_iris_data.md#output)); their `model_data.json` adds `input_source`, `input_key`, `label_key`.

## Optimisation histories (`data/twoelectrode/`)

| file | keys |
|---|---|
| `opt_history.npz` (focus, focus_sym, focus_anchored) | `coeffs`, `cost`, `frac`, `best_I`, `y` |
| `opt_history.npz` (farfield) | `volts`, `frac`, `ovl`, `sig`, `best_I`, `best_Ey`, `thetas` |
| `opt_history.npz` (ffshape) | `xs`, `frac`, `ovl`, `best_I`, `thetas` |
| `opt_history.npz` (fingers) | `volts`, `frac`, `best_I`, `y` |
| `opt_history.npz` (lcfill) | `coeffs`, `frac`, `Elc`, `best_I`, `y` |
| `discrete_history.npz` | `bits` (n, 12), `frac`, `best_I`, `y` |

`best_I` is the latest evaluation's profile, not the best one's (see [`run_2electrode_focus.py`](../api/opt_2electrode/run_2electrode_focus.md#common-structure-of-the-run_2electrode_-scripts)).

## Other files

| file | writer | keys |
|---|---|---|
| `datasets/single_source_sweep.npz` | [`single_source_sweep.py`](../api/root/single_source_sweep.md) | `levels`, `out_norm`, `gain` |
| `datasets/cross_s<k>_L<level>.npz` | [`cross_sweep.py`](../api/root/cross_sweep.md) | `level`, `fixed`, `strip`, `E`, `out_norm` |
| `memory_testing/memory_curve.json` | [`memory_curve.py`](../api/analysis_T/memory_curve.md) | condition → list of $m(d)$ |
| `NN_dataset/T_matrix_dataset_<name>.npz` | [`create_T_matrix_dataset`](../api/root/fun_training.md#create_t_matrix_dataset) | `X`, `T_X` (N, N_y, 3), `y`, `dataset_name` |
