# T-matrix and MNIST

This walk-through uses the stored transfer matrix of `data/source_mnist`, a 3D LC block driven by a 14 × 14 grid of source pixels, as a fixed optical feature map for MNIST, and compares two linear classifiers: one on the raw pixels, one on the detector intensities behind the LC.

**Idea.** For a passive LC the output field is linear in the source amplitudes, $E_c = T_c\,a$ (see [Theory → T-matrix](../theory/reservoir-computing.md#the-t-matrix-formalism)). A digit $x \in [0,1]^{196}$ is fed as the amplitudes of the 196 source pixels. The detector sees $I = \sum_c |T_c x|^2$, a quadratic form in $x$. A linear readout on $I$ is therefore a quadratic classifier on the digit, at the cost of one matrix product per image and no FDTD.

```mermaid
flowchart LR
    MN["MNIST 28×28<br/>block-mean → 14×14"] --> X["x ∈ [0,1]^196"]
    X --> TM["T_matrix.npz<br/>T_Ey, T_Ex, T_Ez<br/>(101520 × 196)"]
    TM --> PX["keep 196 detector pixels<br/>(pixel_sampling)"]
    PX --> I["I = Σ_c #124;T_c x#124;²<br/>min–max per pixel"]
    I --> NN["DenseNN 196-128-64-10<br/>activation linear"]
    X --> NN2["DenseNN 196-128-64-10<br/>raw pixels"]
```

## 1. The transfer matrix

```bash
# loads the three matrices (~1 GB)
python -c "import numpy as np; d=np.load('data/source_mnist/simulation_T/T_matrix.npz'); \
print({k: d[k].shape for k in d.files}, d['use_cw'], d['run_until'])"
```

| key | value |
|---|---|
| `T_Ey`, `T_Ex`, `T_Ez` | (101520, 196) complex128; 101520 = 282 × 360 points of the yz detector plane `monitor_2` |
| `n_complete`, `n_total` | 196, 196 |
| `use_cw`, `run_until` | False, 300.0 |

It was built by 196 MEEP basis runs (one per source pixel, `simulation_T/basis_<i>.npz`) with the now-removed `class_simulation_T.py`. The design: resolution 20, 3D, `cell_size_z` 18, `monitor_2` a 2Ddft plane at λ = 0.532 µm on the left face of `guide_2` (from `data/source_mnist/simulation_data.json`). Because `use_cw` is false, the readers divide $T$ by `run_until` = 300.

The MEEP T-matrix was checked against a direct GPUmeep run with a random seed-42 amplitude ([`plot_tmatrix_vs_gpumeep.py`](../api/analysis_T/plot_tmatrix_vs_gpumeep.md)): intensities match, complex fields differ by conjugation (the time-Fourier sign convention of the two solvers at the time).

## 2. The two configs

`data/NN_data/2_normal_model_mnist/model_data.json`:

```json
{"dataset": "mnist", "layer_sizes": [196, 128, 64, 10], "activation": "linear",
 "dropout": 0.0, "batch_norm": false, "epochs": 30, "lr": 0.001, "batch_size": 128,
 "weight_decay": 0.0001, "val_split": 0.1, "test_split": 0.2}
```

`data/NN_data/2_T_model_mnist/model_data.json` is the same plus

```json
"T_matrix_source": "data/source_mnist", "pixel_sampling": "structural", "pixel_sampling_seed": 42
```

`layer_sizes[0] = 196` in the T config is the number of detector pixels kept out of 101 520. Both nets use `activation: "linear"`, so both are linear classifiers; the only difference is the features.

!!! warning "`structural` sampling"
    The `structural` mode places the 196 pixels on a regular grid of the detector plane (7 × 28 on the 282 × 360 `source_mnist` detector). Until commit `7b2a62f` it could not read the detector shape from the current JSON format and silently used `linspace` along the flat index, so the stored `2_T_model_mnist` results are from that linspace subset; a rerun gives different numbers ([details](../api/root/fun_training.md#_pick_detector_pixels)).

## 3. Train

```bash
python fun_training.py --path data/NN_data/2_normal_model_mnist \
                       --path_T data/NN_data/2_T_model_mnist
```

What happens ([`fun_training.py`](../api/root/fun_training.md)):

1. MNIST is fetched once into `~/scikit_learn_data/` (~50 MB) and downsampled to 70 000 × 196.
2. One stratified 80/20 split (`random_state=42`) is shared by both models.
3. The normal net trains on the raw pixels; it saves `model.pt`, `model_history.json`, `data_split.npz` in its folder.
4. The T-matrix is loaded, divided by 300, 196 rows are selected, $I$ is computed for all 70 000 digits (never forming the full field), normalised per pixel, and the second net trains on it.

Memory: the three T-matrices are 3 × 101520 × 196 complex128 ≈ 0.95 GB in RAM.

## 4. Recorded result

From the stored `model_history.json` files (validation accuracy after 30 epochs; the test accuracy is printed by the script but was not saved):

| model | features | final val acc |
|---|---|---|
| `2_normal_model_mnist` | 196 raw pixels | **0.921** |
| `2_T_model_mnist` | 196 detector intensities | **0.945** |

The LC + intensity detector buys about 2.4 points of accuracy for a linear readout. For comparison, a sigmoid MLP of shape 196-128-10 on raw pixels reached 0.959 test accuracy and its linear twin 0.926 (`scripts/train_mnist_classifiers.py`, RC Project history 2026-07-03/04). The gain comes entirely from the quadratic detector (Theory: [linear vs nonlinear readout](../theory/reservoir-computing.md#linear-vs-nonlinear-readout)).

!!! note "Folder `2_figures_mnist`"
    `data/NN_data/2_figures_mnist/stats.json` reports test accuracies 0.5 / 1.0 over 100 epochs, and its `accuracy.png` shows a validation set of ~14 samples. Those are not MNIST numbers (they look like an Iris-size run written into the MNIST figure folder); do not quote them.

## 5. Variations

- **Iris instead of MNIST**: `data/NN_data/1_normal_model` / `1_T_model` (`T_matrix_source: data/test2D`, 64 detector pixels). Recorded final validation accuracy 1.000 (raw) vs 0.917 (T-matrix): on Iris the raw features are already almost linearly separable.
- **Full projected dataset**: [`create_T_matrix_dataset`](../api/root/fun_training.md#create_t_matrix_dataset) writes `(N, N_y, 3)` complex fields; feasible for Iris, not for MNIST (~100 GB).
- **A new T-matrix**: there is no builder on this branch. A T-matrix is $N_\text{strips}$ forward runs with one strip at unit amplitude; with the current code that is `open_reservoir(path, ["Ey","Ex","Ez"])` and `forward(e_j)` for each basis vector $e_j$, stacked as columns (a sketch, not an existing script; valid only for a design without gain).
