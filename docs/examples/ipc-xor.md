# IPC dataset and the XOR readout

This walk-through follows the September 2026 measurement on the production gain reservoir **05d**: generate a 1000-probe information-processing-capacity (IPC) dataset with signed amplitude encoding, then ask whether a **linear** readout of the reservoir output can compute the XOR of two input signs.

Unlike the [T-matrix example](tmatrix-mnist.md), this reservoir is nonlinear in the field (saturable gain), so every probe is a full FDTD run.

```mermaid
flowchart LR
    S["seed 0 → U ~ U(-1,1)^(1000×4)"] --> F["forward(70·u)<br/>one FDTD per probe"]
    F --> P["ipc.npz.parts/part_K.npz<br/>output = raw complex field"]
    P --> A["--assemble → datasets/ipc.npz"]
    A --> X["train_xor_ipc.py<br/>y = [u_a·u_b < 0]"]
    A --> D["Dambre IPC<br/>(characterization)"]
```

## 1. The design

`data/signal_modulation/05d_ampsweep/simulation_data.json` ([annotated excerpt](../user-guide/data-and-designs.md#simulation_datajson)): a 60 × 10 µm isotropic crystal ($n$ = 1.82) with a 4-level gain block (emission 1.064 µm, pump 0.808 µm, SGMA 1.86e-5, fully inverted start $N_3$ = 30), four 2-µm Ey input strips at y = ±1.25, ±3.75 µm listed in `"sweep_sources"`, a CW Ez pump from above at amplitude 100, and `monitor_2`, a 61-bin DFT line over 0.95–1.2 µm behind the crystal.

`sweep_sources` makes each strip a separate source object with its own scalar amplitude: four input channels ([`open_reservoir`](../api/data_gen/gen_common.md#open_reservoir)).

Operating point (RC Project history, 2026-09-09→14): amp_sat ≈ 73 per strip (half-burn of the inversion), output compression ~32 % at drive 90. The encoding $a = 70u$ puts the strongest probes at the knee.

## 2. Count, generate, assemble

```bash
ARGS="--path data/signal_modulation/05d_ampsweep --n 1000 --scale 70 --components Ey"

python data_gen/generate_ipc_data.py $ARGS --count        # → 1000
```

Each probe $m$ drives the four strips with $70\,u_m$ (negative values are a π phase flip of a real amplitude) and saves the raw complex `monitor_2` Ey field over all 61 bins, plus the extras. On a GPU node, in blocks:

```bash
export RESERVOIR_SOLVER=gpumeep SIMPLESIM_SCRATCH_TAG=ipc05d_$(hostname)
python data_gen/generate_ipc_data.py $ARGS --batch 0 --batch_size 50 --skip_existing
# … batches 1..19 on other tasks/hosts …
python data_gen/generate_ipc_data.py $ARGS --assemble
```

On lips the arrays were run with the `scripts/slurm_*` launchers ([Running](../user-guide/running.md#lips-slurm-f5-and-f5-gpu)); 05-family runs took ~200 s each on an F5-gpu GH200 (memory note `project_05_reservoir_operating_point`). The run window of the design must be settled: the notes give 05d's stationary window as 6000–9000 t.u. (see the warning in [Data and designs](../user-guide/data-and-designs.md#simulation_datajson)).

Result: `datasets/ipc.npz` with `inputs` (1000, 4), `outputs` (1000, 61·n_y) complex, `scale` 70, `encode` `amplitude`, `readout` `field`, and the `m2_*` extras. The recorded 05d set had $n_y$ = 252 pixels (resolution 25 over the 10 µm guide).

!!! tip "Why the raw field"
    Parts never store $|E|^2$. An intensity readout of interfering strips creates $u_a u_b$ terms by itself; storing the field keeps every readout (field, amplitude, intensity) available afterwards ([Theory](../theory/reservoir-computing.md#linear-vs-nonlinear-readout)).

## 3. The XOR readout

```bash
python train_xor_ipc.py --npz data/signal_modulation/05d_ampsweep/datasets/ipc.npz --strips 0 1
python train_xor_ipc.py --npz data/signal_modulation/05d_ampsweep/datasets/ipc.npz --strips 0 1 --features field
```

[`train_xor_ipc.py`](../api/root/train_xor_ipc.md) picks the 1064 nm bin, builds 252 features ($|E|$ by default, or Re/Im), standardises them on the 800 training probes, and trains a logistic regression and a tanh MLP (64–32) by full-batch Adam, plus raw-input and shuffled-label controls. Expected control behaviour: raw-input linear ≈ 50 %, raw-input MLP ≈ 100 %, shuffled ≈ 50 %.

## 4. Recorded results

XOR of input signs, test accuracy, 1000 probes, amplitude $70u$, exit line at 1064 nm (RC My Notes):

| task | \|E\| linear | Re/Im linear | Re/Im MLP |
|---|---|---|---|
| XOR2 | **91.0 %** | 49.5 % | 98.5 % |
| XOR3 | ~chance | **70.5 %** | 96.0 % |
| XOR4 | 68.0 % | 46.0 % | 75.5 % |

Reading:

- **Parity rule.** Even targets (XOR2, XOR4) are readable only through the modulus, odd targets (XOR3) only through the field. The saturable-gain map is odd in the field ([Theory → why only odd](../theory/reservoir-computing.md#why-only-odd-nonlinearity)); the modulus is even. A linear readout must match the parity of the task. The MLP sees both, but a raw-input MLP alone already reaches ~97 %, which defeats the reservoir premise.
- **Medium certificate.** A linear-field surrogate (fit $E_\text{lin} = e_0 + \sum_i u_i e_i$ per pixel on the training set, then the same $|E|$ readout) reaches 90 % on XOR2: interference plus the modulus already solve it. The medium's own share, read from the residual $|E| - |E_\text{lin}|$, scores 75 % (`scripts/xor_linear_control.py`; memory note `project_05_reservoir_operating_point`).

The matching Dambre IPC of the same dataset ([`scripts/ipc_dambre.py`](../api/scripts/ipc_dambre.md); Ey, 1064 nm, degree ≤ 5): $|E|$ 15.7 (even degrees only), Re/Im 30.3 (odd only: 4.0/4 linear, 17/20 degree 3, 9.2 degree 5).

![IPC by encoding and decode](img/ipc_dambre_Ey_comparison.png)

*`data/signal_modulation/05d_ampsweep/figures/ipc_dambre_Ey_comparison.png`. The left group is this dataset.*

## 5. Other encodings with the same generator

| encoding | flags | what changes (RC Project history, 2026-09-09→14) |
|---|---|---|
| span 30–110 | `--offset 70 --scale 40` | parity walls gone, $\lvert E\rvert$ capacity 25.9; XOR2 on $\lvert E\rvert$ drops to 82 %, MLP ceilings best (XOR3 97 %, XOR4 84 %) |
| phase 110 | `--scale 110 --encode phase` (MEEP backend only) | capacity collapses to 8–14: constant intensity starves the gain |
| intensity | `--encode intensity` | an intensity readout spans all degrees |

Encoding rule from the notes: signed amplitude for sign/parity tasks, knee-biased span for general polynomial computing, never phase-only. Adding the transmitted-pump Ez component to the readout (`--components Ex,Ey,Ez`) doubled the linear Re/Im capacity (30.3 → 61.0); [`train_xor_ipc.py`](../api/root/train_xor_ipc.md#gotchas) reads one component only, so use a single-component dataset or reshape by hand.
