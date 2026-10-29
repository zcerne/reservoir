# `fun_training.py`

Trains two classifiers on the same dataset and the same train/test split:

1. a **normal** NN on the raw (min–max normalised) features;
2. a **T-matrix** NN on the reservoir's detector intensity $I = \sum_c |T_c\,x|^2$, computed from a precomputed transfer matrix $T$ (see [T-matrix formalism](../../theory/reservoir-computing.md#the-t-matrix-formalism)).

The dataset (`"iris"` or `"mnist"`) is chosen by the `"dataset"` key in each `model_data.json`. MNIST is block-mean downsampled to 14 × 14 = 196 features so it matches the 196-pixel source grid of the `source_mnist` reservoir.

The T-matrix is applied in linear algebra only. No FDTD runs here, which is valid only for a reservoir that is linear in the field (a passive LC). For gain designs the T-matrix shortcut does not apply (see [Theory](../../theory/reservoir-computing.md#linear-vs-nonlinear-readout)).

## CLI

| flag | default | meaning |
|---|---|---|
| `--path` | `data/NN_data/1_normal_model` | folder with `model_data.json` for the raw-feature NN; outputs are written here |
| `--path_T` | `data/NN_data/1_T_model` | folder with `model_data.json` for the T-matrix NN; outputs are written here |

```bash
python fun_training.py --path data/NN_data/2_normal_model_mnist \
                       --path_T data/NN_data/2_T_model_mnist
```

## Inputs

`model_data.json` keys read (both configs):

| key | default | meaning |
|---|---|---|
| `dataset` | `"iris"` | `"iris"` or `"mnist"`; both configs must agree (the T config falls back to the normal one's), else `ValueError` |
| `layer_sizes` | — (required) | `[in, hidden..., out]`. In the T config, `layer_sizes[0]` is the number of detector pixels to keep; `null` or the full detector size keeps every pixel |
| `activation` | `"relu"` | [`DenseNN`](class_neural_network.md#densenn) activation |
| `dropout`, `batch_norm` | `0.0`, `false` | passed to `DenseNN` |
| `device` | `null` | `DenseNN` device; `null` auto-picks |
| `epochs`, `lr`, `batch_size`, `weight_decay`, `val_split` | 100, 1e-3, 32, 1e-4, 0.1 | passed to `DenseNN.fit` |
| `test_split` | `0.2` | read from the **normal** config only; used for the shared split |

T config only:

| key | default | meaning |
|---|---|---|
| `T_matrix_source` | — (required) | design folder holding `simulation_T/T_matrix.npz` |
| `pixel_sampling` | `"linspace"` | `"linspace"`, `"random"` or `"structural"` (see [`_pick_detector_pixels`](#_pick_detector_pixels)) |
| `pixel_sampling_seed` | `42` | seed for `"random"` |
| `pixel_grid` | absent | detector shape `[n_y, n_z]` for `"structural"`, overriding the one read from the source JSON (the code uses it as the detector shape, not as point counts) |

`T_matrix.npz` keys read: `T_Ey`, `T_Ex`, `T_Ez` (each `(N_y_total, N_strips)` complex), and optionally `n_complete`, `n_total`, `use_cw`, `run_until` (format in [Data and designs](../../user-guide/data-and-designs.md#t-matrix-files-simulation_t)).

## Outputs

In each of `--path` and `--path_T`:

| file | content |
|---|---|
| `model.pt` | `DenseNN` state dict |
| `model_history.json` | per-epoch `train_loss`, `val_loss`, `val_acc` |
| `data_split.npz` | `X_tr`, `X_te`, `y_tr`, `y_te` (for the T model, `X_*` are the normalised intensities) |

Test accuracy is printed (`test accuracy: ...`) but not saved.

## Procedure (`__main__`)

1. Load both configs; check the datasets agree.
2. `X_full, y = _load_dataset_normalized(dataset)`; one stratified split with `train_test_split(test_size=cfg_n["test_split"], random_state=42)`; both models use the same indices.
3. Train and save the normal model.
4. Load `T_matrix.npz` directly. If `n_complete < n_total`, raise `RuntimeError`. If the file says it was built **without** CW (`use_cw` false) and `run_until > 0`, divide every `T_c` by `run_until` (the time-domain DFT accumulates the steady field times the run length; this rescales to a field amplitude).
5. Check `X_full.shape[1] == T_Ey.shape[1]` (feature count = number of source strips), else `ValueError`.
6. Pick detector pixels, project with [`_apply_T_pixelwise`](#_apply_t_pixelwise), form $I = \sum_{c\in\{y,x,z\}}|E_c|^2$, min–max normalise **each pixel over the whole dataset** (pixels with zero range become 0), train, save.

The full `(N, N_y_total, 3)` field is never formed. For MNIST on `source_mnist` that array would be 70000 × 101520 × 3 complex values (the code comment estimates ~100 GB).

## Functions

### `create_T_matrix_dataset`

```python
create_T_matrix_dataset(folder_path: str, dataset_name: str = "iris") -> str
```

Applies the full T-matrix to every sample of a dataset and saves the projected fields.

| parameter | type | default | meaning |
|---|---|---|---|
| `folder_path` | `str` | — | design folder with `simulation_T/T_matrix.npz` |
| `dataset_name` | `str` | `"iris"` | `"iris"` or `"mnist"` |

Writes `<folder_path>/NN_dataset/T_matrix_dataset_<dataset_name>.npz` with `X` (N, N_strips), `T_X` (N, N_y_total, 3) complex in order (Ey, Ex, Ez), `y` (N,), `dataset_name`. Returns the `NN_dataset` directory path.

Raises `FileNotFoundError` if `T_matrix.npz` is missing, `RuntimeError` if it is incomplete, `ValueError` if the feature count differs from `N_strips`. Applies the same `run_until` rescaling as `__main__`.

!!! warning
    The docstring says the file is `T_matrix_dataset.npz`; the code writes `T_matrix_dataset_<dataset_name>.npz`. For MNIST the `T_X` array is the ~100 GB array the `__main__` path avoids; use this function for Iris-size data only. Nothing in the repo calls it.

### `_pick_detector_pixels`

```python
_pick_detector_pixels(n_pixels: int, N_y_total: int, mode: str, seed: int = 42,
                      source_path: str | None = None, grid_override=None) -> np.ndarray
```

Chooses `n_pixels` flat indices into the detector.

| `mode` | rule |
|---|---|
| `"linspace"` | `np.linspace(0, N_y_total - 1, n_pixels, dtype=int)` along the flat index (legacy default) |
| `"random"` | `default_rng(seed).choice(N_y_total, n_pixels, replace=False)` |
| `"structural"` | a regular `n_y_pts × n_z_pts` grid on the 2D detector; detector shape from `grid_override` or [`_detector_shape_from_source`](#_detector_shape_from_source). `n_y_pts` starts at `round(sqrt(n_pixels·n_y/n_z))` and is decreased until it divides `n_pixels`. Falls back to `"linspace"` when the shape is 1-D, and with a printed warning when it is unknown or `n_y·n_z ≠ N_y_total` |

Any other mode raises `ValueError`. Returns an int array of length `n_pixels`.

!!! note "`structural` before commit `7b2a62f`"
    `_detector_shape_from_source` used to look only for a legacy `objects` list with `class == "sensor"`, so on current JSONs `"structural"` silently became `"linspace"`. The stored `2_T_model_mnist` results (config `"structural"`, no `pixel_grid`) were trained on that linspace subset; a rerun now samples a 7 × 28 grid on the 282 × 360 `source_mnist` detector.

### `_detector_shape_from_source`

```python
_detector_shape_from_source(source_path: str) -> tuple[int, int] | None
```

Reads `<source_path>/simulation_data.json` and returns the flattened detector shape `(n_y, n_z)` of `monitor_2` (top-level key with its size under `position.size`, or the legacy `objects` list): 2D → `(round(size_y·res) + 2, 1)`; 3D → `(round(size_y·res) + 2, round(cell_size_z·res))`. `source_mnist`: `(282, 360)` = the 101 520 T-matrix rows. Returns `None` if the file or `monitor_2` is missing, or anything raises.

### `_apply_T_pixelwise`

```python
_apply_T_pixelwise(T_matrices, X, idx_px) -> np.ndarray
```

| parameter | type | meaning |
|---|---|---|
| `T_matrices` | tuple `(T_Ey, T_Ex, T_Ez)` | each `(N_y_total, N_strips)` |
| `X` | `(N_samples, N_strips)` real | source vectors |
| `idx_px` | `(n_pixels,)` int | detector rows to keep |

Returns `T_X` of shape `(N_samples, n_pixels, 3)`, component order (Ey, Ex, Ez). Rows are subsampled **before** the matrix product. The output dtype is `complex64` when the T-matrix itemsize is ≤ 8 bytes, else `complex128`.

### `_build_and_train`

```python
_build_and_train(cfg: dict, X_tr, X_te, y_tr, y_te, layer_sizes: list) -> DenseNN
```

Builds a [`DenseNN`](class_neural_network.md#densenn) from the config keys above, prints the device and the model, fits it, prints the test accuracy and returns the model.

## Internal helpers

| name | one line |
|---|---|
| `_load_config(path)` | `json.load(<path>/model_data.json)` |

## Recorded results

From the `model_history.json` files in `data/NN_data/` (validation accuracy at the last epoch; test accuracy was printed, not stored):

| run | dataset | features | activation | epochs | final val acc |
|---|---|---|---|---|---|
| `2_normal_model_mnist` | MNIST 14×14 | 196 raw pixels | linear | 30 | 0.921 |
| `2_T_model_mnist` | MNIST 14×14 | 196 detector intensities of `source_mnist` | linear | 30 | 0.945 |
| `1_normal_model` | Iris | 4 raw | linear | 100 | 1.000 |
| `1_T_model` | Iris | 64 detector intensities (`T_matrix_source: data/test2D`) | linear | 100 | 0.917 |

The MNIST pair is the walk-through in [Examples → T-matrix and MNIST](../../examples/tmatrix-mnist.md).

## Gotchas

- The error message for an incomplete T-matrix suggests `sbatch slurm.sh <path> build-T-LC`. `slurm.sh` and the T-matrix builder `class_simulation_T.py` were removed on 2026-07-28 (commit `4d17990`); there is no T-matrix builder on this branch. Existing `T_matrix.npz` files still load.
- Intensity normalisation uses min and max over **all** samples, including the test split (a mild leak of test statistics into the features).
