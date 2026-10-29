# Pipeline overview

The Reservoir repository is the experiment layer of an optical reservoir computer. The physics engines live in three sibling libraries:

| library | role here |
|---|---|
| **LCrelax** | relaxes the liquid-crystal director / Q-tensor texture of a design |
| **SimpleSim** | reads a design folder (`simulation_data.json`), builds the geometry, calls LCrelax, runs the FDTD, writes the monitors |
| **MEEP** / **GPUmeep** | the FDTD engines SimpleSim drives (MEEP on CPU with MPI, GPUmeep on GPU with JAX) |

This repository adds the reservoir-specific parts: input encodings, dataset generators that run one full FDTD per probe, readouts and training, tasks (MNIST, Balance Scale, XOR), and the T-matrix and memory analyses. The capacity and nonlinearity analysis of the datasets (`characterization/`, `scripts/`) is documented in [Characterization](characterization.md), and the plotting tools in [Figures](figures.md).

!!! note "Branch state"
    The repo is on branch `minimal-focusproject-style`. On 2026-07-28 (commit `4d17990`) the root was stripped to a bare SimpleSim wrapper: the reservoir-specific engine classes (`class_simulation*.py`, `class_voltage_reservoir.py`, the mirror/SLM/electrode/Poisson classes, `slurm*.sh`) were removed. Everything that still imports them is marked **legacy** in these pages; it is documented as the record of earlier results. See [Known issues](../known-issues-core.md).

## End to end

```mermaid
flowchart TD
    D["design folder<br/>simulation_data.json"] --> R["LC relax (LCrelax)<br/>via SimpleSim Simulation.relax()"]
    R --> LC["simulation/lc_fields_&lt;key&gt;.npz"]
    LC --> F["FDTD (MEEP or GPUmeep)<br/>via SimpleSim Simulation.run()"]
    D --> F
    F --> M["simulation_&lt;backend&gt;/<br/>monitor_2_&lt;tag&gt;.npz, n2f_map_&lt;tag&gt;.npz, ..."]

    subgraph datasets["datasets (one FDTD per probe)"]
        G["data_gen/generate_*_data.py<br/>open_reservoir → forward(E)"] --> P["datasets/&lt;name&gt;.npz.parts/part_K.npz"]
        P -->|"--assemble"| DS["datasets/&lt;name&gt;.npz<br/>inputs, outputs (raw complex field), extras"]
    end
    M --> G

    subgraph tmatrix["T-matrix path (linear reservoirs; builder removed)"]
        TB["basis runs, one per strip<br/>(class_simulation_T.py, legacy)"] --> TM["simulation_T/T_matrix.npz<br/>T_Ey, T_Ex, T_Ez"]
    end
    F -.-> TB

    TM --> FT["fun_training.py<br/>I = Σ#124;T x#124;² → DenseNN"]
    TM --> CT["analysis_T/class_cavity_T.py<br/>cavity model"]
    DS --> CH["characterization/ (Validator, IPC, ...)"]
    DS --> XOR["train_xor_ipc.py<br/>XOR readout"]
    DS --> BAL["scripts/train_balance_scale_*.py"]
    FT --> MN["MNIST / Iris accuracy"]
    XOR --> TASK["XOR2 accuracy"]
    CH --> IPC["capacity, nonlinearity order"]
```

## Stage by stage

| stage | what happens | script(s) | reads | writes |
|---|---|---|---|---|
| 1. design | geometry, LC block, sources, monitors, gain medium as JSON | hand-written; [format](data-and-designs.md#the-design-folder) | — | `simulation_data.json` |
| 2. LC relax | director / Q-tensor equilibrium for the block's anchoring (and fields) | [`run.py --relax-only`](../api/root/run.md); also inside every `forward` (cache load) | JSON | `simulation/lc_fields_<key>[_<design-suffix>].npz` |
| 3. FDTD | one forward run of the whole cell | [`run.py`](../api/root/run.md), [`_run_pumponly.py`](../api/root/run_pumponly.md), [`single_source_sweep.py`](../api/root/single_source_sweep.md), [`cross_sweep.py`](../api/root/cross_sweep.md) | JSON, LC cache | `simulation_<backend>/<monitor>[_<suffix>].npz`, `figures/`, `results/<run>/` |
| 4a. datasets | many FDTD runs, one per probe input, parts then assemble | [`data_gen/generate_*_data.py`](../api/data_gen/gen_common.md) | JSON, LC cache | `datasets/<name>.npz(.parts/)` |
| 4b. T-matrix | one FDTD per input strip; $E_\text{out} = T\,a$ for any input $a$ | builder removed; existing files used by [`fun_training.py`](../api/root/fun_training.md), [`analysis_T/`](../api/analysis_T/class_cavity_T.md) | `simulation_T/basis_*.npz` | `simulation_T/T_matrix.npz` |
| 5. training | linear / MLP readout on the reservoir output | [`fun_training.py`](../api/root/fun_training.md) (`DenseNN`), [`train_xor_ipc.py`](../api/root/train_xor_ipc.md) (NumPy Adam) | T-matrix or dataset | `model.pt`, `model_history.json`, `data_split.npz` |
| 6. tasks and metrics | MNIST / Iris classification, XOR of signs, Balance Scale, IPC capacity, memory curve | the training scripts above; [`analysis_T/memory_curve.py`](../api/analysis_T/memory_curve.md); `characterization/` | | accuracies, capacities |

### Which path for which reservoir

- **Passive LC reservoir** (no gain): the field map $E_\text{out}(E_\text{in})$ is exactly linear once the texture is fixed (measured $1-R^2 \approx 10^{-31}$, RC How good is reservoir). Then $N_\text{strips}$ basis runs give the whole map, the **T-matrix**, and any dataset follows by matrix products. The nonlinearity comes only from the detector, $I = |E|^2$.
- **Gain reservoir** (dye or Nd:YAG `sted` block): the field map is itself nonlinear (saturable gain), so the T-matrix does not apply. Every probe is a full FDTD run through [`open_reservoir`](../api/data_gen/gen_common.md#open_reservoir). This is the current line of work (`data/signal_modulation/`, production design 05d).

Details in [Theory](../theory/reservoir-computing.md).

## Where things run

| machine | engine | how |
|---|---|---|
| workbox (local) | MEEP CPU for small 2D runs; plotting; NumPy-only analyses | `python run.py ...` |
| smaug1/2 (RTX 4090) | GPUmeep | the root launchers [`_ampsweep_gpu_smaug.sh`](../api/root/launchers.md#_ampsweep_gpu_smaugsh), [`_pumponly_smaug.sh`](../api/root/launchers.md#_pumponly_smaugsh) |
| lips F5-gpu (GH200, aarch64) | GPUmeep | Slurm arrays in `scripts/` |
| lips F5 (AMD CPU, 128 cores) | MEEP + MPI | Slurm arrays in `scripts/` |

See [Running](running.md).

## The common data contract

1. **Datasets store the raw complex field.** No generator applies $|E|^2$ before saving a part; intensity is an assemble-time option (`--readout intensity`) or an analysis choice. Reason: a detector $|E|^2$ on a linear field already produces every second-order product, so an intensity dataset cannot tell a linear medium from a nonlinear one (RC How good is reservoir, §3).
2. **Probe tables are deterministic from `--seed`.** Every array task rebuilds the same table and runs only its own items.
3. **One part file per probe**, written immediately (`<out>.npz.parts/part_KKKKKK.npz`); assemble checks that no index is missing.
4. **Scratch per process.** Concurrent forwards on one design need distinct `SIMPLESIM_SCRATCH_TAG` values.

Formats: [Data and designs](data-and-designs.md).
