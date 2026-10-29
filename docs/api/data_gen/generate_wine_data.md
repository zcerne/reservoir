# `data_gen/generate_wine_data.py`

!!! warning "Legacy: does not run on this branch"
    Same structure and the same breakage as [`generate_iris_data.py`](generate_iris_data.md): it calls `data_gen/run_voltage_reservoir.py` (absent; the file is in `scripts/`), defaults to `data_gen/data/...` paths, and drives the voltage-reservoir engine removed on 2026-07-28. Earlier outputs: `data/NN_data/4_electrodes_wine/`.

The Wine variant: 13 features → 13 electrode voltages, top and bottom electrodes identical. Default design per the docstring: `data/2_2D_electrodes` (26 × 8 µm reservoir, 13 electrodes per face at 2 µm pitch).

## CLI

| flag | default | meaning |
|---|---|---|
| `--template` | `data_gen/data/2_2D_electrodes` | template design |
| `--out` | `data_gen/data/NN_data/4_electrodes_wine` | output folder |
| `--n-samples` | `0` | cap (0 = all 178) |
| `--v-min` | `-10.0` | |
| `--v-max` | `10.0` | |

## Functions

`load_wine()` (sklearn Wine: (178, 13), 3 classes) and the same `normalize_and_map_to_voltage`, `prepare_design_folder`, `set_voltages_in_json`, `run_one_sample`, `main` as [`generate_iris_data.py`](generate_iris_data.md#functions); the only differences are the dataset loader and the default folders.

## Output

`<out>/wine_dataset.npz` with `X`, `X_norm`, `V`, `I_out`, `y`, `labels`, `label_names` (same meaning as the Iris file).

Recorded test accuracy (from `data/NN_data/4_figures_wine/stats.json`): normal NN 0.556, reservoir NN 0.972.
