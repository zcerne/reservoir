# `data_gen/`: dataset generators

The scripts that turn a fixed design into probe datasets. All current generators share one engine, [`_gen_common.py`](gen_common.md): [`open_reservoir`](gen_common.md#open_reservoir) loads the design once and returns `forward(E)`, which runs a full SimpleSim relax + FDTD for one input vector and returns the raw complex readout field. Each probe is saved as a part file the moment it finishes, and `--assemble` gathers the parts into the dataset (see [work-item modes](gen_common.md#work-item-modes)).

| script | dataset | probes | consumer |
|---|---|---|---|
| [`generate_ipc_data.py`](generate_ipc_data.md) | `ipc.npz` | i.i.d. $u \sim U[-1,1]$ per channel; amplitude, intensity or phase encoding | Dambre IPC (n6), linear residual (n2), Volterra (n5), MODES, [`train_xor_ipc.py`](../root/train_xor_ipc.md) |
| [`generate_gr_data.py`](generate_gr_data.md) | `gr.npz` | a few bases × noisy replicas | generalisation rank (with the IPC kernel rank) |
| [`generate_amplitude_sweep_data.py`](generate_amplitude_sweep_data.md) | `amp_sweep.npz` | unit directions × drive levels | amplitude-dependent BLA (n3) |
| [`generate_superposition_data.py`](generate_superposition_data.md) | `superposition.npz` | base pool + combinations $\alpha E_1 + \beta E_2$ | superposition test (n1) |
| [`generate_harmonics_data.py`](generate_harmonics_data.md) | `harmonics.npz` | tone phase sweep | harmonic / intermodulation distortion (n4) |
| [`generate_balance_scale_data.py`](generate_balance_scale_data.md) | `balance_scale.npz` | the 625 UCI Balance Scale samples on 4 strips | Balance Scale readout training |
| [`generate_nn_reference.py`](generate_nn_reference.md) | the four sets above | a small NN instead of FDTD (seconds) | calibration of the characterization suite |
| [`assemble_stream.py`](assemble_stream.md) | — | — | low-memory assembly of large IPC part directories |
| [`run_threshold_sweep.py`](run_threshold_sweep.md) | `simulation/threshold_point.npz` | one run per `thr_*` design | pump-threshold curve (reads a legacy path) |
| [`generate_iris_data.py`](generate_iris_data.md), [`generate_wine_data.py`](generate_wine_data.md), [`generate_synthetic_data.py`](generate_synthetic_data.md) | `*_dataset.npz` | one electrode-voltage run per sample | legacy voltage reservoir; do not run on this branch |

The analyses that consume these datasets are in the characterization section (e.g. [`Validator`](../characterization/class_reservoir_validator.md#validator), [`dambre_ipc`](../characterization/n6_dambre.md#dambre_ipc)).

Common rules:

- Parts always store the raw complex field; $|E|^2$ is only an assemble-time option (`--readout intensity`) or an analysis choice.
- The probe table depends only on `--seed` and the generator's arguments; pass the same arguments to the compute and the assemble calls.
- Concurrent processes on one design need different `SIMPLESIM_SCRATCH_TAG` values.
- Diagnostic monitors (2Ddft maps, snapshots, population traces) are dropped from every forward by default ([`DROP_SENSOR_TYPES`](gen_common.md#module-constants)).

File formats: [Data and designs](../../user-guide/data-and-designs.md#characterization-datasets-datasetsnpz). How to launch them locally, on smaug and on lips: [Running](../../user-guide/running.md#stage-4-datasets).
