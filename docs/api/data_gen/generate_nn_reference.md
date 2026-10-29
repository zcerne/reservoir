# `data_gen/generate_nn_reference.py`

Reference datasets that calibrate the characterization suite against **known** systems. A small neural network stands in for the reservoir: its hidden-layer activation is the "reservoir state" a linear readout taps. The script writes the same four datasets as the FDTD generators (`ipc`, `superposition`, `amp_sweep`, `harmonics`) by pushing inputs through `forward(x) = hidden activations`. No MEEP, no cluster; it runs in seconds.

- `--activation linear`: hidden = $W_1 x$, purely linear. The suite must report LINEAR (null control).
- `--activation sigmoid`: hidden = $\sigma(W_1 x + b_1)$, a known nonlinearity (docstring: "odd-degree spectrum"), as a reference to compare the LC reservoir against.

## CLI

| flag | type | default | meaning |
|---|---|---|---|
| `--activation` | `linear` \| `sigmoid` \| `tanh` \| `relu` | required | hidden activation |
| `--out_dir` | str | required | datasets go to `<out_dir>/datasets/` |
| `--hidden` | int | `32` | hidden width = state dimension |
| `--n_ipc` | int | `200` | IPC probes |
| `--seed` | int | `0` | network seed |
| `--n_in` | int | `4` | input channels (rank ≤ n_in) |
| `--gain` | float | `1.0` | pre-activation scale (stronger nonlinear mixing) |
| `--depth` | int | `1` | hidden layers (for the random net) |
| `--from_model` | str | `None` | trained `DenseNN` checkpoint; its hidden layer becomes the state |
| `--model_in` | int | `196` | input dimension of that checkpoint (14 × 14 MNIST = 196) |

```bash
python data_gen/generate_nn_reference.py --activation linear  --out_dir data/reservoir_clasifications/05_linearNN
python data_gen/generate_nn_reference.py --activation sigmoid --out_dir data/reservoir_clasifications/06_nonlinearNN
```

## Functions

### `build_forward`

```python
build_forward(activation, hidden=32, seed=0, epochs=400, lr=0.1,
              n_in=4, gain=1.0, depth=1) -> (forward, n_in, acc)
```

- `n_in == 4 and depth == 1`: trains a 4 → `hidden` → 3 MLP on standardised **Iris** with full-batch gradient descent (`epochs`, `lr`), softmax cross-entropy, weights $\mathcal N(0, 0.5)$. `forward(x) = act(gain·(x W_1^T) + b_1)`. `acc` = training accuracy.
- otherwise: an **untrained** random network with `depth` hidden layers, $W \sim \mathcal N(0, 1/\sqrt{d_\text{prev}})$, $b \sim \mathcal N(0, 0.1)$. `acc = nan`.

`forward` takes the real part of its input and flattens it.

### `build_forward_from_model`

```python
build_forward_from_model(model_path, in_dim, hidden, act, out_dim=10) -> (forward, in_dim, nan)
```

Builds `DenseNN([in_dim, hidden, out_dim], activation=act, device="cpu")` from [`class_neural_network`](../root/class_neural_network.md#densenn), loads `model_path`, and uses `net.net[:-1]` (everything except the last `Linear`) as the state map.

### `gen_ipc`

```python
gen_ipc(forward, n_strips, out, n=200, seed=0)
```

$U \sim U[-1,1]^{n\times n_\text{strips}}$. Saves `inputs`, `outputs` (float64), `readout="state"`, `components="hidden"`.

### `gen_superposition`

```python
gen_superposition(forward, n_strips, out, n_base=10, n_trials=40, seed=1)
```

Independent Gaussian `E1`, `E2` per trial (`n_base` is accepted but unused), Gaussian `alpha`, `beta`. Saves `E1`, `E2`, `alpha`, `beta`, `out1`, `out2`, `out_combo`, `components`.

### `gen_amp_sweep`

```python
gen_amp_sweep(forward, n_strips, out, levels=(0.1, 0.3, 1, 3, 10), n_probes=12, seed=2)
```

Gaussian directions (not normalised, unlike the FDTD generator) × levels. Saves `inputs`, `outputs`, `level_id`, `levels`, `components`.

### `gen_harmonics`

```python
gen_harmonics(forward, n_strips, out, tones=(3, 5), n_t=64, seed=3, spread=True, tone_amp=1.0)
```

Real-cosine multi-tone drive $E(t_j) = \sum_k \cos(m_k t_j)\,U_k$. With `spread` (and `n_strips ≥ len(tones)`) tone $k$ drives a contiguous block of $1/\text{len(tones)}$ of the inputs, at `tone_amp` each. Reason (code comment): driving a single channel fails when that channel is dead (MNIST corner pixels are always 0) and barely moves the pre-activation of a many-input net. Saves `outputs`, `inputs` (zeros, not the drive), `t`, `tones`, `amps` (ones), `components`.

### `main`

Builds the forward map and writes `ipc.npz`, `superposition.npz`, `amp_sweep.npz`, `harmonics.npz` into `<out_dir>/datasets/`.

## Internal helpers

| name | one line |
|---|---|
| `_act_fn(activation)` | `linear` → identity, `tanh` → `np.tanh`, anything else → sigmoid |

## Recorded uses

`reservoir_clasifications/05_linearNN`, `06_nonlinearNN` (Iris), `07_highrank_NN` (16 inputs → rank 16), `08_strongmix_NN` (gain 4), `09/10_*NN_mnist` (MNIST-trained classifiers via `--from_model`), `11_reluNN_mnist` (RC Project history, 2026-07-03/04). Lesson recorded there: the MODES (linear) metrics cannot separate the linear from the nonlinear net (same rank); the nonlinearity shows in n4 and IPC.

## Gotchas

- `--activation relu` is accepted by the CLI, but `_act_fn` maps it to **sigmoid** in `build_forward`. Only `--from_model` uses a real ReLU (through `DenseNN`).
- For `tanh` in the Iris-trained branch the backward pass uses the sigmoid derivative $h(1-h)$ instead of $1-h^2$.
- `gen_harmonics` stores `inputs` as zeros and `amps` as ones regardless of `tone_amp` and `spread`.
