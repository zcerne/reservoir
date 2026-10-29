# `random_sigmoid_reference`

`characterization/random_sigmoid_reference.py` — a random-sigmoid reference
"reservoir" (extreme-learning-machine style): 4 inputs → 200 sigmoid units with
fixed random weights. It runs the **same two probes** as the physical devices so
their numbers can be put side by side:

1. **Harmonics (method D):** tones 3 and 5 on channels 0 and 1, $N_t=64$,
   $x(t_j)=\sum_k A\cos(f_k t_j)\,e_k$, analysed with
   [`harmonic_specter`](n4_harmonics_distortion.md#harmonic_specter).
2. **Balance scale:** the dataset's raw 4 inputs → network → 200 features →
   the softmax-ridge readout of
   [`train_balance_scale_readout.py`](../scripts/train_balance_scale_readout.md)
   (70/30 split, 5 repeats, detector-count sweep by sub-sampling units).

## Command line

```bash
python characterization/random_sigmoid_reference.py \
    --balance /home/ziga/Lips_project/reservoir_runs/04_LC_4src/datasets/balance_scale.npz
```

| flag | type | default | meaning |
|---|---|---|---|
| `--balance` | str | required | `balance_scale.npz` with `inputs` `(625, 4)` and `labels` |
| `--gain` | float | `1.5` | sigmoid gain: how deep into the nonlinear regime the layer works |
| `--seed` | int | `0` | weight seed |
| `--n_t` | int | `64` | harmonics sweep length |

Prints the scalar entries of the harmonics result and one line per unit count
`N` with mean ± std test accuracy, then a fixed reference line:
"raw-4 logistic ~0.89 | MLP ~0.96 | LC peak 0.937 | iso peak 0.927". Writes nothing.

It imports `softmax_ridge` from `scripts/train_balance_scale_readout.py`
(adds `scripts/` to `sys.path`).

## Functions

### `make_nn`

```python
make_nn(n_in=4, n_out=200, gain=1.5, seed=0) -> callable
```

$W\sim\mathcal N(0,1)/\sqrt{n_\text{in}}$ `(n_out, n_in)`, $b\sim\mathcal N(0,1)$;
returns `nn(x) = 1/(1 + exp(-gain·(x Wᵀ + b)))`. The gain scales the bias too.

### `harmonics_probe`

```python
harmonics_probe(nn, tones=(3, 5), chans=(0, 1), n_t=64, amp=1.0) -> dict
```

Builds the phase-sweep drive (real cosines, the generator's convention) and
returns `{"outputs": nn(X) as complex, "inputs", "t", "tones", "amps"}` — the
`harmonics.npz` layout. Inputs are **not** standardized here; `amp` is in raw
input units.

### `balance_probe`

```python
balance_probe(nn, npz, n_points=(10, 25, 50, 100, 200), repeats=5,
              test_frac=0.3, seed=0) -> list[(N, mean, std)]
```

Standardizes the raw inputs with the statistics of the **whole** dataset,
computes the 625 × 200 hidden states, then for each `N` and repeat draws `N`
random units and a fresh random 70/30 split and trains `softmax_ridge`. Prints
and returns `(N, mean_acc, std_acc)` rows.

### `main`

CLI entry point.

## Recorded results

No output of this script is recorded in the vault. Its reference line quotes
the balance-scale numbers it is meant to be compared with; the measured
reference networks of [`train_balance_scale_nn.py`](../scripts/train_balance_scale_nn.md)
are logistic 0.861, identity MLP 0.866 and sigmoid MLP 0.947 test accuracy
(`data/NN_data/balance_scale_nn_summary.json`). A different benchmark — a random
4→252 sigmoid ELM scored with Dambre IPC — reached 115/125 at gain 1 (`RC - Project history`, 2026-09-09→14).
