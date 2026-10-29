# `train_xor_ipc.py`

Is the reservoir's cross-strip nonlinearity **usable** for computation? This script builds the XOR-of-signs task from an IPC dataset and trains readouts on the reservoir output.

**Task.** The IPC inputs are $u \sim U(-1,1)^4$ (one per strip). For a strip pair $(a, b)$ the label is $y = [u_a u_b < 0]$. XOR is not linearly separable in the inputs, so a **linear** readout can solve it only if the reservoir output already contains the product $u_a u_b$.

**Models** (all trained by full-batch Adam in NumPy, no external ML library):

| name | features | what it tests |
|---|---|---|
| `reservoir/linear` | reservoir output | the reservoir-computing verdict |
| `reservoir/MLP` | reservoir output | upper bound with a nonlinear readout (tanh 64–32) |
| `raw-inputs/linear` | the 4 inputs | control: should sit near 50 % |
| `raw-inputs/MLP` | the 4 inputs | control: should be near 100 % |
| `reservoir/linear SHUFFLED` | reservoir output, labels permuted | must drop to ~50 % |

## CLI

| flag | default | meaning |
|---|---|---|
| `--npz` | `/home/ziga/Lips/resevoir/data/signal_modulation/05d_ampsweep/datasets/ipc.npz` | IPC dataset (hard-coded path on the workbox lips mount) |
| `--strips` | `0 1` | 0-based strip pair `a b` |
| `--features` | `amplitude` | `amplitude` (\|E\|), `intensity` (\|E\|²), `field` (Re, Im), or `all` (\|E\| over every wavelength bin) |
| `--test` | `200` | number of test samples (the last `--test` of a seeded permutation) |
| `--epochs` | `400` | Adam steps (full batch) |
| `--seed` | `0` | permutation, initialisation and shuffle seed |
| `--out` | `None` | if set, `np.savez` of the results |

```bash
python train_xor_ipc.py --npz <design>/datasets/ipc.npz --strips 0 1
python train_xor_ipc.py --npz <design>/datasets/ipc.npz --strips 0 1 --features field
```

## Features

The script reads `inputs` (M, 4), `outputs` (M, …) complex, and `m2_freqs` if present. It reshapes `outputs` to `(M, n_comp, n_lam, n_y)` (component-major; `n_comp` from the `components` key, 1 if absent) with `n_lam = len(m2_freqs)` (61 if absent) and, unless `--features all`, takes the bin closest to $1/1.064$ (the 1064 nm signal line; the middle bin when `m2_freqs` is absent) of every stored component. It prints the components, wavelength count and sensor points it found.

| `--features` | X |
|---|---|
| `amplitude` | $\lvert E_k\rvert$ per pixel (default) |
| `intensity` | $\lvert E_k\rvert^2$ |
| `field` | $[\operatorname{Re}E_k, \operatorname{Im}E_k]$, strictly linear in the field |
| `all` | $\lvert E\rvert$ over every bin |

Features are standardised with the training-set mean and std; no PCA (the split happens before any fitting).

!!! warning "Why `amplitude` and not `intensity` is the default"
    Squaring at the detector creates the cross term $u_a u_b$ by interference of the strips' fields, so an `intensity` readout credits the detector, not the medium, with the product. `field` is the hardest test (no product can appear in a linear map of the field unless the medium made it).

## Output

Printed table: train and test accuracy for every model. With `--out`, one key per model name (`/` and spaces replaced by `_`), each a `(train_acc, test_acc)` pair.

## Internal helpers

| name | one line |
|---|---|
| `sigmoid(z)` | $1/(1+e^{-z})$ |
| `Linear(nf, rng)` | logistic-regression layer, `W ~ N(0, 1/√nf)`, with `forward`/`backward` |
| `MLP(nf, rng, h1=64, h2=32)` | two tanh hidden layers, He-normal init |
| `train(Xtr, ytr, Xte, yte, model, epochs, lr=1e-3, wd=1e-4)` | full-batch Adam on binary cross-entropy with L2 `wd`; returns (train acc, test acc) at threshold logit 0 |
| `linear(nf)`, `mlp(nf)` | factories bound to the script's `rng` |

## Recorded results

On the 05d IPC set (1000 probes, amplitude $70u$, readout at 1064 nm), from RC My Notes (2026-09):

| task | \|E\| linear | Re/Im linear | Re/Im MLP |
|---|---|---|---|
| XOR2 | **91.0 %** | 49.5 % | 98.5 % |
| XOR3 | ~chance | **70.5 %** | 96.0 % |
| XOR4 | 68.0 % | 46.0 % | 75.5 % |

This script computes only pair XOR (XOR2). The XOR3 row matches the purpose of `scripts/xor3_signed.py` (three-strip parity with sign-faithful decodes); which script produced the XOR4 row is not recorded (inference: one of the `scripts/xor*` scripts). A linear-field surrogate control (`scripts/xor_linear_control.py`) reaches 90 % on XOR2 with no medium at all; the medium's own contribution, read from the residual $\lvert E\rvert - \lvert E_\text{lin}\rvert$, scores 75 % (memory note `project_05_reservoir_operating_point`). See [Examples → IPC and XOR](../../examples/ipc-xor.md).

## Gotchas

- Every stored component enters the features. Before commit `7b2a62f` the reshape assumed one component and mixed `--components Ex,Ey,Ez` blocks across frequency rows; slice a single component beforehand if that is what you want.
- The raw-input controls are built with `make(4)`, i.e. four inputs hard-coded.
