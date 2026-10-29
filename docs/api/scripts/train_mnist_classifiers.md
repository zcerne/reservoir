# `train_mnist_classifiers`

`scripts/train_mnist_classifiers.py` — trains two MNIST classifiers with the
same architecture (196 → hidden → 10 on 14 × 14 block-mean MNIST), one with a
**linear** hidden activation and one **nonlinear**, mirroring the
`05_linearNN` / `06_nonlinearNN` reference convention, then classifies the test
set.

## Command line

```bash
python scripts/train_mnist_classifiers.py --hidden 128 --epochs 40
```

| flag | type | default | meaning |
|---|---|---|---|
| `--hidden` | int | `128` | hidden width |
| `--epochs` | int | `40` | training epochs |
| `--lr` | float | `1e-3` | learning rate |
| `--batch_size` | int | `128` | mini-batch |
| `--target_size` | int | `14` | MNIST downsample (14 → 196 features) |
| `--nonlinear_act` | `sigmoid`/`tanh`/`relu` | `sigmoid` | activation of the nonlinear net |
| `--out` | str | `data/NN_data/mnist_classifiers` | output folder |

Uses `class_neural_network.DenseNN` and `_load_mnist_downsampled_normalized`
from the repo root ([`class_neural_network`](../root/class_neural_network.md));
needs PyTorch, and scikit-learn for the confusion matrices. Split: the first
60 000 samples train, the last 10 000 test; `DenseNN.fit` holds out 10 % of the
training set for validation.

**Outputs** in `--out`: `linear_mnist.pt`, `nonlinear_mnist.pt` (via
`DenseNN.save`, which also writes `<name>_history.json`),
`confusion.png` (skipped with a message if plotting fails), `results.json`
(`activation`, `test_acc`, `per_class_acc`, `layers`, `val_acc_final` per model).

## Functions

### `main`

```python
main() -> int
```

## Recorded results

`data/NN_data/mnist_classifiers/results.json` (layers `[196, 128, 10]`): linear
test accuracy 0.9257, sigmoid 0.9594.
