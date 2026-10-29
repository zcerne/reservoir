# `class_neural_network.py`

A small PyTorch multilayer perceptron (`DenseNN`) used as the trained readout, plus loaders for the two classification datasets the T-matrix pipeline uses (Iris and 14×14 MNIST). Nothing in this file is reservoir-specific.

Consumers: [`fun_training.py`](fun_training.md), [`data_gen/generate_nn_reference.py`](../data_gen/generate_nn_reference.md) (`--from_model`), and `scripts/train_mnist_classifiers.py` / `scripts/train_voltage_reservoir.py`.

Dependencies: `numpy`, `torch`, `scikit-learn`.

## Dataset loaders

### `_load_iris_normalized`

```python
_load_iris_normalized() -> tuple[np.ndarray, np.ndarray]
```

`sklearn.datasets.load_iris()`, every feature min–max scaled to [0, 1] over the full set.

| returns | shape | dtype |
|---|---|---|
| `X_norm` | (150, 4) | float64 in [0, 1] |
| `y` | (150,) | int, 0 = setosa, 1 = versicolor, 2 = virginica |

### `_load_mnist_downsampled_normalized`

```python
_load_mnist_downsampled_normalized(target_size: int = 14) -> tuple[np.ndarray, np.ndarray]
```

Loads all 70 000 MNIST digits with `fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff")`, divides by 255, and block-mean downsamples each 28×28 image to `target_size × target_size`.

| parameter | type | default | meaning |
|---|---|---|---|
| `target_size` | `int` | `14` | output side length; must divide 28 (valid: 14, 7, 4, 2) |

Returns `X` of shape `(70000, target_size**2)` (float32 in [0, 1]) and `y` of shape `(70000,)` (int, 0–9). Raises `ValueError` if `28 % target_size != 0`.

Side effect: the first call downloads about 50 MB into `~/scikit_learn_data/` (sklearn's cache).

### `_load_dataset_normalized`

```python
_load_dataset_normalized(name: str) -> tuple[np.ndarray, np.ndarray]
```

Dispatch on `name.lower().strip()`: `"iris"` → `_load_iris_normalized()` (150 × 4, 3 classes); `"mnist"` → `_load_mnist_downsampled_normalized(14)` (70000 × 196, 10 classes). Any other name raises `ValueError("unknown dataset ...")`.

## Classes

### `DenseNN`

```python
DenseNN(layer_sizes: list, activation: str = "relu", dropout: float = 0.0,
        batch_norm: bool = False, device: str | None = None)
```

A fully connected network, a subclass of `torch.nn.Module`.

| parameter | type | default | meaning |
|---|---|---|---|
| `layer_sizes` | `list[int]` | — | `[input_dim, hidden1, ..., output_dim]`; at least two entries, else `ValueError` |
| `activation` | `str` | `"relu"` | one of `relu`, `tanh`, `sigmoid`, `leaky_relu`, `linear` (`nn.Identity`); applied after every hidden layer, not after the output layer |
| `dropout` | `float` | `0.0` | `nn.Dropout(p)` after each hidden activation when > 0 |
| `batch_norm` | `bool` | `False` | `nn.BatchNorm1d` before each hidden activation |
| `device` | `str \| None` | `None` | `"cuda"`, `"cpu"`, `"mps"`; `None` picks `cuda` if available, else `cpu` |

Layer order per hidden layer: `Linear → [BatchNorm1d] → activation → [Dropout]`. The last `Linear` has no activation; the network outputs logits.

Weights are initialised by `_init_weights`: Kaiming-normal (`nonlinearity="relu"`) for every `nn.Linear` weight, zeros for the biases. This is used for every activation, including `sigmoid` and `linear`.

**Attributes**

| attribute | meaning |
|---|---|
| `net` | the `nn.Sequential` stack |
| `device` | `torch.device` the model lives on; inputs are moved there inside `fit`/`predict`/`score` |
| `history` | dict filled by `fit` (empty until then) |

!!! note "`activation: linear` is a linear classifier"
    With `"linear"` every layer is affine, so the whole network is one affine map followed by softmax. The `model_data.json` files in `data/NN_data/` use `"linear"`; the comparison raw-features vs reservoir-features is therefore a comparison of linear readouts.

#### `forward`

```python
model.forward(x: torch.Tensor) -> torch.Tensor
```

`self.net(x)`: logits of shape `(batch, output_dim)`.

#### `fit`

```python
model.fit(X: np.ndarray, y: np.ndarray, epochs: int = 100, lr: float = 1e-3,
          batch_size: int = 32, weight_decay: float = 1e-4,
          val_split: float = 0.1, verbose: bool = True) -> dict
```

Trains with Adam (`lr`, `weight_decay`), cross-entropy loss, and a cosine-annealing LR schedule with `T_max=epochs`.

| parameter | type | default | meaning |
|---|---|---|---|
| `X` | `ndarray` (N, input_dim) | — | features; cast to float32 |
| `y` | `ndarray` (N,) | — | integer class labels |
| `epochs` | `int` | `100` | passes over the training part |
| `lr` | `float` | `1e-3` | Adam learning rate |
| `batch_size` | `int` | `32` | mini-batch size (shuffled each epoch) |
| `weight_decay` | `float` | `1e-4` | Adam L2 weight decay |
| `val_split` | `float` | `0.1` | fraction held out for validation; at least one sample |
| `verbose` | `bool` | `True` | print loss/accuracy every 10 epochs |

The validation subset is drawn with `torch.randperm`, so it is not seeded here; seed torch yourself for reproducibility. On CUDA the loader uses pinned memory and non-blocking copies.

Returns `history = {"train_loss": [...], "val_loss": [...], "val_acc": [...]}`, one entry per epoch, also stored in `self.history`.

#### `predict`

```python
model.predict(X: np.ndarray) -> np.ndarray
```

Arg-max class per row, as a NumPy int array. Sets the model to `eval()` mode.

#### `predict_proba`

```python
model.predict_proba(X: np.ndarray) -> np.ndarray
```

Softmax probabilities, shape `(N, output_dim)`.

#### `score`

```python
model.score(X: np.ndarray, y: np.ndarray) -> float
```

Accuracy `mean(predict(X) == y)`.

#### `save`

```python
model.save(path: str) -> None
```

Writes `state_dict()` to `path` (e.g. `model.pt`). If `history` is not empty it also writes `<path without extension>_history.json` (e.g. `model_history.json`).

#### `load`

```python
model.load(path: str) -> DenseNN
```

Loads a `state_dict` (with `map_location=self.device`) and, if present, the matching `_history.json`. The receiving model must have been constructed with the same `layer_sizes`, `activation`, `batch_norm` and `dropout`; the file stores weights only. Returns `self`.

## Internal helpers

| name | one line |
|---|---|
| `DenseNN._init_weights` | Kaiming-normal weights, zero biases for every `nn.Linear` |

## Example

```python
from class_neural_network import DenseNN, _load_dataset_normalized
from sklearn.model_selection import train_test_split

X, y = _load_dataset_normalized("iris")
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
net = DenseNN([4, 64, 32, 3], activation="linear", device="cpu")
net.fit(Xtr, ytr, epochs=100)
print(net.score(Xte, yte))
net.save("model.pt")          # also writes model_history.json
```
