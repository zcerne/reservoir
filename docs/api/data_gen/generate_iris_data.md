# `data_gen/generate_iris_data.py`

!!! warning "Legacy: does not run on this branch"
    It runs `run_voltage_reservoir.py` from the **`data_gen/`** directory (`HERE / "run_voltage_reservoir.py"`), which does not exist there; the file is in `scripts/`. The default design and output folders are also built from `HERE` (`data_gen/data/...`), not the repo's `data/`. The voltage-reservoir engine it drives (`class_voltage_reservoir`, electrodes + Poisson) was removed on 2026-07-28. The stored outputs of earlier runs are in `data/NN_data/3_electrodes_iris/`.

Generates (input voltages, output intensity) pairs for Iris by running the electrode-driven LC reservoir and FDTD once per sample.

Pipeline per sample (docstring):

1. Normalise the 4 features to [0, 1] (per-feature min–max over the full set).
2. Map linearly to a voltage in `[--v-min, --v-max]`.
3. Top and bottom electrodes identical (`voltages_y_min[k] = voltages_y_max[k]`).
4. Director from the electrostatics + LC relax.
5. FDTD; read `simulation/output_sensor.npz`.
6. $I(y) = |E_x|^2 + |E_y|^2$ (first frequency row if 2-D).

## CLI

| flag | default | meaning |
|---|---|---|
| `--template` | `data_gen/data/1_2D_electrodes` | template design (its JSON is copied per run) |
| `--out` | `data_gen/data/NN_data/3_electrodes_iris` | output folder |
| `--n-samples` | `0` | cap on samples (0 = all 150) |
| `--v-min` | `-10.0` | voltage of a feature's minimum |
| `--v-max` | `10.0` | voltage of a feature's maximum |

## Functions

| function | signature | what it does |
|---|---|---|
| `load_iris` | `() -> (X, labels, label_names)` | sklearn Iris, (150, 4) float64, int64 labels |
| `normalize_and_map_to_voltage` | `(X, v_min=-10.0, v_max=10.0) -> (X_norm, V)` | per-feature min–max → [0, 1] → `v_min + X_norm·(v_max − v_min)` |
| `prepare_design_folder` | `(template_folder, work_folder, n_electrodes)` | copies the template JSON into `work_folder` with `voltages_y_min/max = [0]*n`, `voltages_x_min/max = []` |
| `set_voltages_in_json` | `(folder, voltages)` | writes `voltages_y_min = voltages_y_max = voltages` into the work JSON |
| `run_one_sample` | `(work_folder, voltages) -> ndarray` | sets the voltages, runs the driver as a subprocess, returns $I(y)$; `RuntimeError` on a non-zero exit or missing `output_sensor.npz` |
| `main` | `()` | runs every sample in `<out>/_work_design/`, prints an ETA, saves the dataset |

## Output

`<out>/iris_dataset.npz`:

| key | shape | meaning |
|---|---|---|
| `X` | (N, 4) | raw features |
| `X_norm` | (N, 4) | [0, 1] features |
| `V` | (N, 4) | electrode voltages |
| `I_out` | (N, n_y) | output intensity profile |
| `y` | (n_y,) | y axis, `linspace(-sy/2, sy/2)` with `sy = output_sensor.position.size` |
| `labels` | (N,) | class index |
| `label_names` | (3,) | class names |

The stored `data/NN_data/3_electrodes_iris/model_data.json` says the input is 200 floats of `I_out`. Recorded test accuracy (from `data/NN_data/3_figures_iris/stats.json`): normal NN 0.933, reservoir NN 0.733.
