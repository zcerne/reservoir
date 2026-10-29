# `train_balance_scale_nn`

`scripts/train_balance_scale_nn.py` — the **nonlinearity yardstick** on the
UCI Balance Scale task. 625 samples, 4 attributes (left weight, left distance,
right weight, right distance), 3 classes; the label compares the products
$LW\cdot LD$ and $RW\cdot RD$, a degree-2 function that no linear readout of the
raw features can express (unlike Iris, which is linearly separable). It trains:

- multinomial logistic regression on the raw (standardized) features — the linear floor;
- an **identity** MLP, hidden $=W_1x$ — the null control;
- a **sigmoid** MLP, hidden $=\sigma(W_1x+b_1)$ — a known nonlinearity.

The gap between the identity and sigmoid nets is what nonlinearity buys on this
task — the number a reservoir has to beat.

## Command line

```bash
python scripts/train_balance_scale_nn.py
python scripts/train_balance_scale_nn.py --hidden 32 --epochs 4000 --seed 0
```

| flag | type | default | meaning |
|---|---|---|---|
| `--hidden` | int | `32` | hidden width |
| `--epochs` | int | `4000` | full-batch gradient steps |
| `--lr` | float | `0.5` | learning rate |
| `--seed` | int | `0` | split and weight seed |
| `--test_frac` | float | `0.3` | test fraction |
| `--root` | str | `data/NN_data` | output root |

**Inputs:** downloads `balance-scale.data` from the UCI archive once into
`data/balance_scale/` (60 s timeout) and reuses it afterwards.

**Outputs:**

- `<root>/6_linearNN_balance/` and `<root>/6_nonlinearNN_balance/`: `balance_scale_model.npz` (`W1`, `b1`, `W2`, `b2`, `mu`, `sd`, `activation`, `classes`, `train_idx`, `test_idx`, `acc_train_acc`, `acc_test_acc`) and `balance_scale_metrics.json`;
- `<root>/balance_scale_nn_summary.json` with all three models and `nonlinearity_gain_test_acc`.

## Functions

### `load_balance_scale`

```python
load_balance_scale() -> (X, y, margin)
```

`X` `(625, 4)` floats, `y` class index in `CLASSES = ["L", "B", "R"]`,
`margin = LW·LD − RW·RD`.

### `train_mlp`

```python
train_mlp(Xtr, ytr, Xte, yte, activation, hidden=32, epochs=4000, lr=0.5, seed=0, n_out=3)
    -> (metrics_dict, (W1, b1, W2, b2))
```

Full-batch softmax-regression MLP in numpy (one hidden layer, cross-entropy,
plain gradient descent, weights $\mathcal N(0,0.5^2)$, zero biases). Note the
identity net also has the bias `b1`, so it is affine. Returns
`dict(activation, hidden, epochs, train_acc, test_acc)` and the weights.

### `logistic_baseline`

```python
logistic_baseline(Xtr, ytr, Xte, yte, epochs=4000, lr=0.5, n_out=3) -> dict
```

Multinomial logistic regression on the raw features; returns
`dict(model="logistic_regression_raw", train_acc, test_acc)`.

### `main`

CLI entry point; standardizes `X` with full-dataset mean and std before the split.

## Recorded results

`data/NN_data/balance_scale_nn_summary.json` (defaults): logistic test 0.861,
identity MLP 0.866, sigmoid MLP 0.947; nonlinearity gain +8.0 points. Other
scripts quote the rounded references "logistic ~0.89, sigmoid MLP ~0.96".
