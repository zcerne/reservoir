# `plotting/nn_ipc_1000.py`

1000-probe Dambre IPC of the random-sigmoid reference network (an ELM-style layer), as a baseline for the physical devices. The layer is the one in [`characterization/random_sigmoid_reference.py`](../characterization/random_sigmoid_reference.md) (`make_nn(n_in=4, n_out=200, gain=1.5, seed=0)`), and the probe protocol matches the devices' 1000-probe IPC sets: u ~ Uniform[−1, 1]⁴, `max_degree` 5.

A plain script with no command line. It needs no dataset: the probes are drawn with `np.random.default_rng(0)`.

```bash
python plotting/nn_ipc_1000.py
```

**Output:** `<REPO>/data/reservoir_types/n6_dambre_ipc_nn1000_field.png` via [`plot_n6_dambre_ipc`](plot_function_n6_dambre_ipc.md) (suffix `_nn1000_field`), where `REPO` is the absolute path `/home/ziga/Nextcloud/Doktorski/Projects/Reservoir/gitcode`. Prints the total, nonlinear fraction, threshold, channels used and the rank bound.

See the example figure on the [`plot_function_n6_dambre_ipc`](plot_function_n6_dambre_ipc.md) page.

## Notes

- `dambre_ipc` is called with its default `max_features`, i.e. its own evenly spaced subsample of the 200 neurons (default `max(8, M // 10)` = 100), not the PCA reduction (`_reduce_state`) used for the physical devices. *Inference:* the NN and device numbers are therefore reduced differently; whether that matters for the comparison has not been checked.
- The file name says `field`, but a real-valued network has no field/intensity distinction.
