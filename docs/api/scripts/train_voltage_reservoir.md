# `train_voltage_reservoir`

`scripts/train_voltage_reservoir.py` — trains a `DenseNN` on the output of the
(older) voltage-encoded reservoir, configured by a `model_data.json` in the
dataset folder.

## Command line

```bash
python scripts/train_voltage_reservoir.py --path data/NN_data/3_electrodes_iris
```

| flag | default | meaning |
|---|---|---|
| `--path` | required | folder containing `model_data.json` |
| `--no-normalize` | off | skip per-feature min–max normalization to [0, 1] |

**`model_data.json` keys** (defaults in parentheses): `layer_sizes` (required;
`layer_sizes[0]` must equal the feature count), `input_source`
(`"iris_dataset.npz"`), `input_key` (`"I_out"`), `label_key` (`"labels"`),
`activation` (`"relu"`), `dropout` (0.0), `batch_norm` (false), `epochs` (100),
`lr` (1e-3), `batch_size` (32), `weight_decay` (1e-4), `val_split` (0.1),
`test_split` (0.2), `dataset` (printed only).

**Outputs** next to `model_data.json`: `model.pt` (state dict),
`model_history.json` (training history plus `test_accuracy`, `test_size`,
`train_size`), `data_split.npz` (`X_tr`, `X_te`, `y_tr`, `y_te`, `idx_tr`,
`idx_te`). Stratified split with `random_state=42`.

Needs PyTorch and scikit-learn; imports `DenseNN` from the repo root (still
present).

## Functions

| function | signature | what it does |
|---|---|---|
| `_load_config` | `_load_config(folder: Path) -> dict` | reads `model_data.json` |
| `_load_features` | `_load_features(folder, cfg) -> (X float32, y int64)` | loads the npz; `FileNotFoundError`/`KeyError` with hints |
| `_normalize_features` | `_normalize_features(X) -> X` | per-feature min–max to [0, 1] (constant features divided by 1) |
| `main` | `main()` | CLI |

## Recorded results

`data/NN_data/3_electrodes_iris/model_history.json` (layers `[200, 64, 32, 3]`,
activation `linear`): test accuracy 0.733 on 30 samples.
