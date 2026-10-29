# `data_gen/generate_synthetic_data.py`

!!! warning "Legacy: does not run on this branch"
    Same structure and breakage as [`generate_iris_data.py`](generate_iris_data.md) (missing `data_gen/run_voltage_reservoir.py`, `data_gen/data/...` defaults, removed voltage-reservoir engine). Earlier outputs: `data/NN_data/5_electrodes_synthetic/`.

A synthetic 4-input, 3-class dataset that is **not** linearly separable, so the reservoir's nonlinearity can add value (Iris and Wine were already linearly separable in the raw features, per the docstring).

**Labelling: nested 4-D shells.** $x_i \sim \mathcal N(0,1)$ i.i.d., $r = \lVert x\rVert$, classes = tertiles of the empirical $r$. The optimal boundary is quadratic, so a linear classifier on raw $x$ cannot separate the shells.

## CLI

| flag | default | meaning |
|---|---|---|
| `--template` | `data_gen/data/1_2D_electrodes` | template design |
| `--out` | `data_gen/data/NN_data/5_electrodes_synthetic` | output folder |
| `--n-samples` | `150` | dataset size (~50 per class) |
| `--seed` | `42` | sampling seed |
| `--v-min` | `-10.0` | |
| `--v-max` | `10.0` | |

## Functions

### `make_synthetic`

```python
make_synthetic(n_samples: int, seed: int = 42) -> (X, labels, label_names)
```

`X` (n, 4) standard normal, `labels` 0/1/2 by the tertile edges of $r$, `label_names` like `"r<1.62"`, `"1.62<=r<2.20"`, `"r>=2.20"` (edges depend on the sample).

The other functions (`normalize_and_map_to_voltage`, `prepare_design_folder`, `set_voltages_in_json`, `run_one_sample`, `main`) are the same as in [`generate_iris_data.py`](generate_iris_data.md#functions). Module constants: `N_FEATURES = 4`, `N_CLASSES = 3`.

## Output

`<out>/synthetic_dataset.npz` with `X`, `X_norm`, `V`, `I_out`, `y`, `labels`, `label_names`.
