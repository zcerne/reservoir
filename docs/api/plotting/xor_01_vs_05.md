# `plotting/xor_01_vs_05.py`

XOR readout task on the 01 block + gain and 05 cavity designs, built from the existing IPC probe sets: no new FDTD. The IPC set drives the reservoir with 1000 amplitude vectors u ∈ [−1, 1]⁴, so labels are built from the signs of the drives and a ridge readout is fitted to the recorded state.

A linear reservoir cannot do XOR: the label is not an affine function of u, so any readout of an affine state sits at chance. XOR accuracy therefore measures usable nonlinear capacity directly, which kernel rank and KR − GR do not (see [`plot_kr_gr_spectra`](plot_kr_gr_spectra.md)). Two controls, which must sit at chance, are computed: the same ridge fitted on the four raw drive amplitudes, and on the state's affine part.

- **XOR2:** parity of the signs of the first two drives (second-order interaction);
- **XOR4:** parity of all four (fourth-order interaction).

`ridge_accuracy` and `labels` are imported by [`xor_encoding_02`](xor_encoding_02.md).

## Command line

```text
python plotting/xor_01_vs_05.py [--paths PATHS [PATHS ...]]
       [--labels LABELS [LABELS ...]] [--drive DRIVE] [--lam LAM] [--out OUT]
```

| flag | default | meaning |
|---|---|---|
| `--paths` | `/home/ziga/Lips_project/reservoir_runs/reservoir_types/block_iso_gain/01`, `/home/ziga/Lips_project/reservoir_runs/05_cav_4src` | reservoir directories |
| `--labels` | `"01 block + gain"`, `"05 cavity"` | legend labels |
| `--drive` | `100` | drive tag |
| `--lam` | `1e-3` | ridge strength |
| `--out` | `<repo>/data/reservoir_types/xor_01_vs_05.png` | figure path |

**Inputs:** `<path>/datasets/ipc_4src_a<drive>.npz` (`inputs`, `outputs`).
**Outputs:** `<out>` (160 dpi), `<out>.pdf`, and `<out>.json` with `results` (design, task, N, test, sd, train, d_eff, gap), `controls`, `drive`, `lam`. A results table and the controls are printed.

```bash
python plotting/xor_01_vs_05.py
python plotting/xor_01_vs_05.py --drive 100 --lam 1e-3
```

![XOR accuracy](img/xor_01_vs_05.png)

*Example output with the defaults (2026-08-11).*

## Settings

| constant | value | meaning |
|---|---|---|
| `N_LIST` | `[10, 25, 50, 100, 200, 400, 600]` | detector counts (skipped if larger than available) |
| `N_DRAWS` | `12` | random detector subsets and splits per N; their spread is the error bar |
| `TRAIN_FRAC` | `0.7` | train fraction |
| `SEED` | `0` | RNG seed |
| `COLORS` | `["#0a6ebd", "#d1701a"]` | one per design |

## Functions

### `features`

```python
features(out) -> np.ndarray
```

Complex readout → `[Re | Im]` real columns.

### `ridge_accuracy`

```python
ridge_accuracy(Xtr, ytr, Xte, yte, lam) -> tuple[float, float, float]
```

Ridge regression on ±1 labels, sign at test. Features are standardised on the **training** set only. Solves in the smaller of feature space (`XᵀX + λM·I`) or sample space (`XXᵀ + λM·I`), with an intercept from the means. Returns `(test accuracy, train accuracy, d_eff)`, with d_eff = Σ s²/(s² + λM), the effective number of fitted parameters.

### `labels`

```python
labels(U, n_bits) -> np.ndarray
```

+1 if an even number of the first `n_bits` drives are positive, else −1.

### `evaluate`

```python
evaluate(X, y, rng, lam, n_list, n_draws) -> list[dict]
```

For each N in `n_list` (up to the number of detectors, `X.shape[1] // 2`): `n_draws` random train/test splits, each with a random subset of N detectors (both the Re and Im column of each). Returns `{"N", "test", "sd", "train", "d_eff", "gap"}` per N.

### `control_accuracy`

```python
control_accuracy(U, X, y, rng, lam) -> list[dict]
```

Chance-level controls: ridge on `U` itself, and on the affine part of the state (least-squares fit of X on [U, 1] over the first 70 % of samples, then applied to all). Returns `{"control", "test", "sd"}` per control.

### `main`

```python
main() -> None
```

Two panels (XOR2, XOR4): test accuracy against detector count, log x, chance line at 0.5.

## Notes

- Only two colours: with more than two `--paths`, the extra ones are not processed.
- The controls are written to the JSON and printed but not drawn.
