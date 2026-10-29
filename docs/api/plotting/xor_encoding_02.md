# `plotting/xor_encoding_02.py`

XOR accuracy against readout size for **one** input encoding, field and intensity readout (`block_iso_gain/02`). Labels are the parity of the signs of the drive variables u (XOR2: two channels; XOR4: all four), via [`xor_01_vs_05.labels`](xor_01_vs_05.md#labels).

What the sign means depends on the encoding. Under amplitude encoding u < 0 is a π phase flip and XOR is an even function of u, so an intensity readout (also even) can do it, while a field readout must use the medium's small even component. Under intensity encoding the drive is u → √((u + 1)/2), monotonic and non-negative, so the sign only means "above or below half-max": no parity structure, both readouts on equal footing, and the task needs a non-monotonic response.

Channels are **PCA components** of the readout, not raw detectors: with 61 wavelengths × 200 points × 3 components (73 200 real features) against 1000 probes, a detector subset would measure the subset.

## Command line

```text
python plotting/xor_encoding_02.py --npz NPZ [--label LABEL] [--lam LAM] [--out OUT]
```

| flag | default | meaning |
|---|---|---|
| `--npz` | **required** | `{inputs, outputs}` npz (the IPC probe set, or its readout columns pulled from the parts) |
| `--label` | `"intensity encoding"` | suptitle label |
| `--lam` | `1e-3` | ridge strength |
| `--out` | `<repo>/data/reservoir_types/xor_encoding_02.png` | figure path |

**Outputs:** `<out>` (160 dpi), `<out>.pdf`; a table of task, readout, k, test accuracy and spread.

```bash
python plotting/xor_encoding_02.py --npz <readouts npz> --label "intensity encoding"
```

## Settings

`KS = [10, 25, 50, 100, 200, 400]` PCA channels, `N_SPLIT = 8` random splits per k (seed 0), `TRAIN = 0.7`.

## Functions

### `pca`

```python
pca(F, k) -> np.ndarray
```

Centred PCA scores `Fc @ Vt[:k].T`.

### `main`

```python
main() -> None
```

Readouts: field = `[Re X | Im X]`, intensity = `|X|²`. For each task and readout, accuracy (mean ± sd over splits) of [`ridge_accuracy`](xor_01_vs_05.md#ridge_accuracy) on the first k PCA scores.

## Notes

- The PCA basis is fitted on **all** samples before the train/test split, so test samples shape the features. This is an unsupervised leak (labels are not used), but `xor_01_vs_05` takes care to standardise on training data only. See [known issues](../../known-issues-plotting.md).
- The suptitle always starts "XOR on block_iso_gain/02 —".
