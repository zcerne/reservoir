# Characterizing a reservoir

This page is the workflow for answering "how good is this reservoir?": which
metric answers which question, which dataset each needs, how to generate and
analyse it, and the traps that have produced wrong numbers before. Definitions
and formulas: [Theory → Characterization metrics](../theory/characterization.md).
How designs and datasets are laid out: [Data and designs](data-and-designs.md);
how to run simulations: [Running](running.md).

## Which metric answers which question

| question | metric | module | dataset | readout to look at |
|---|---|---|---|---|
| How many independent linear channels? | SVD of the best linear map: `rank`, $N_\text{eff}$, cond | [`m1`](../api/characterization/m1_best_linear_approx.md) | `ipc.npz` (or `superposition.npz`) | field |
| How many output dimensions, model-free? Does the readout lift them? | covariance PCA, expansion ratio | [`m2`](../api/characterization/m2_covariance_PCA.md) | same | field and $\lvert E\rvert^2$ |
| Does the device actually scramble inputs? | sum rule, off-diagonal energy, mode delocalization | [`m3`](../api/characterization/m3_sum_rule_and_mixing.md) | same | field |
| Is the map linear at all? | superposition violation | [`n1`](../api/characterization/n1_superposition.md) | `superposition.npz` | field |
| How much output variance is not linear? | held-out $1-R^2$ | [`n2`](../api/characterization/n2_linear_residual.md) | `ipc.npz` | field |
| **At what drive** does the nonlinearity switch on? | drift of the BLA across levels | [`n3`](../api/characterization/n3_amplitude_dependant.md) | `amp_sweep.npz` | field |
| Which orders exist (harmonics, intermods)? Odd only? | power by order, THD, IMD, distortion fraction | [`n4`](../api/characterization/n4_harmonics_distortion.md) | `harmonics.npz` | **complex field** |
| How much variance does each polynomial order add? | Volterra gains | [`n5`](../api/characterization/n5_voltera_series.md) | `ipc.npz` | field |
| What can a linear readout compute, by degree? | Dambre IPC | [`n6`](../api/characterization/n6_dambre.md), [`ipc_dambre.py`](../api/scripts/ipc_dambre.md) | `ipc.npz` (Uniform[−1, 1] inputs) | every decode you could build in hardware |
| Does the output escape the input subspace? | PCA PR, $R^2(k)$ | [`n7`](../api/characterization/n7_dimention_expansion.md) | `ipc.npz` | field and $\lvert E\rvert^2$ |
| Where is the CW operating point of a gain reservoir? | self-consistent $N_3$, $I$ | [`i_sat_search.py`](../api/characterization/i_sat_search.md) | design JSON only | — |
| Does it help on a real task? | Balance Scale accuracy vs detector count, XOR | [`train_balance_scale_readout.py`](../api/scripts/train_balance_scale_readout.md), [`xor_*`](../api/scripts/xor_linear_control.md) | `balance_scale.npz`, `ipc.npz` | intensity / field |

Rule of thumb from the vault: **downstream task accuracy is the ground-truth
ranking**; capacity and nonlinearity explain it. Capacity ties do not
contradict accuracy differences (memory: at matched IPC budget two sensors tied
while the balance-scale readout still favoured one, 0.95 vs 0.92).

## Workflow

```mermaid
flowchart TD
  D["design folder<br/>simulation_data.json"] --> G["data_gen/generate_*<br/>--index / --batch, raw complex field parts"]
  G -->|"local, smaug queues,<br/>Orion or lips arrays"| P["datasets/*.npz.parts/"]
  P --> A["--assemble<br/>datasets/*.npz"]
  A --> V["Validator / plot_main.py<br/>stats_data/ + figures/"]
  A --> I["scripts/ipc_dambre.py<br/>decode comparison"]
  A --> T["task readouts<br/>balance scale, XOR"]
```

### 1. Generate the datasets

Each method needs its own probe set; one Uniform[−1, 1] `ipc.npz` feeds MODES,
n2, n5, n6 and n7. Generators are documented under
[`data_gen`](../api/data_gen/generate_ipc_data.md); all store the **raw complex
field** per component in part files, and a readout (`--readout intensity`) is
applied only at assembly, so switching readouts never costs a regeneration.

| dataset | generator | sizes recommended in the vault | production runs |
|---|---|---|---|
| `superposition.npz` | `generate_superposition_data.py` | 15–30 trials | `--n_base 8 --n_trials 40 --scale 10` |
| `ipc.npz` (n2) | `generate_ipc_data.py` | 40–60 probes | — |
| `amp_sweep.npz` | `generate_amplitude_sweep_data.py` | 5 levels × 10 | `--levels 1,10,30,50,100,200,400 --n_probes 3` |
| `harmonics.npz` | `generate_harmonics_data.py` | $N_t$ 32–64 | `--tones 3,5 --channels 0,1 --n_t 64 --amps A,A` |
| `ipc.npz` (n5) | `generate_ipc_data.py` | 120–150 | — |
| `ipc.npz` (n6) | `generate_ipc_data.py` | 150–300 with a capped readout | `--n 400 --scale 10`; 05d: `--n 1000 --scale 70` |

(Sizes from `RC - How good is reservoir` §5; production arguments from the
scripts in [`scripts/`](../api/scripts/shell-smaug-workbox.md).) Where to run:

- **One machine, small design:** call the generator directly; `--skip_existing` makes it resumable.
- **smaug / workbox queues:** [`shell-smaug-workbox`](../api/scripts/shell-smaug-workbox.md) (`capacity_4src.sh`, `cpu_ipc_worker.sh`, …).
- **Orion (CPU, MEEP):** [`slurm_char_array.sh`](../api/scripts/slurm-orion.md#slurm_char_arraysh).
- **lips (GPU gpumeep on F5-gpu, MEEP on F5):** [`slurm_lips_array.sh`](../api/scripts/slurm-lips.md#slurm_lips_arraysh), [`slurm_lips_cpu.sh`](../api/scripts/slurm-lips.md#slurm_lips_cpush) and the dedicated `slurm_ipc_*.sh`.

Then assemble once (one process, seconds): the same generator command with
`--assemble`.

### 2. Run the analysis

From Python:

```python
import sys
sys.path.insert(0, "characterization")
from class_reservoir_validator import Validator

v = Validator("data/lasing_testing/04_LC_4src")   # datasets found locally or on a mirror
v.run_all()
print(v.report())
```

Or from the shell, with figures:

```bash
python plotting/plot_main.py --path data/lasing_testing/04_LC_4src \
    [--component Ex,Ey] [--max-order 6] [--rel-thresh 1e-9] [--suffix _a10] [--skip-cached]
python characterization/plot_characteristics.py --path <design> [--out DIR] [--skip-cached]
python characterization/class_reservoir_validator.py --path <design>    # text only, defaults
```

What happens:

- **Dataset lookup** per file: `<design>/datasets/`, then the same `data/<group>/<design>` under `~/Orion/resevoir`, the Nextcloud checkout, `~/resevoir`, `~/Lips/resevoir`, then `~/Lips_project/reservoir_runs/<design>` (override with `RESERVOIR_DATA_ROOTS`). Each probe has a 2 s timeout so a dead sshfs mount cannot hang the run.
- **Caching:** results go to `<design>/stats_data/<method><suffix><comp_tag>.npz`, fingerprinted with the source dataset's path, size and mtime (and the component slice, and `max_order`/`rel_thresh` for n4). A changed dataset triggers a recompute.
- **Both views:** for complex data, every nonlinearity method reports `*_field` and `*_intensity`.
- **IPC** (`dambre`): the state is PCA-reduced to `min(max(4, M//10), max(4, rank))` leading components, then scored up to degree 3.

### 3. Read the results

- **MODES:** `rank` ≤ number of inputs for any linear map; $N_\text{eff}$ close to the input count and `cond` near 1 mean every input channel is usable. Check `m3_mix.delocalization`: a pass-through has full rank but no mixing.
- **Field linear?** n1 violation, n2 $1-R^2$, n3 drift, n5 nonlinear fraction near zero on the **field** view mean the medium is linear; any nonlinearity is then the detector's. For a passive LC reservoir that is the expected result (field $1-R^2\approx10^{-31}$).
- **Order and parity:** n4 power by order and n6 IPC by degree. Saturable gain gives odd orders on the signal field and even orders in $|E|^2$ and in the Ez pump channel ([why](../theory/characterization.md#parity-why-only-odd-orders)).

![field vs intensity IPC on 04_LC_4src](img/char_n6_04_LC_4src_intensity.png)

The figure is the intensity view of `04_LC_4src` (degree 2: 10.00 of 10,
degree 3: 0.92); the field view of the same data has degree 1: 4.00, degree 3:
19.43 and nothing at degree 2 — the parity split in one picture.

### 4. Compare decodes with `ipc_dambre.py`

For the question "what would a real detector see?", score the same dataset under
four decodes — $|E|$, $|E|^2$, signed amplitude, Re/Im — out of sample:

```bash
python scripts/ipc_dambre.py --npz data/signal_modulation/05d_ampsweep/datasets/ipc.npz \
    --max-deg 5 --fig data/signal_modulation/05d_ampsweep/figures/ipc_dambre.png
```

It needs 4 inputs and an `m2_freqs` key (it picks the 1.064 µm bin). For other
readouts build decode files first, as
[`make_comb_decodes.py`](../api/scripts/make_comb_decodes.md) does for the comb.
Recorded rule from 05d: **signed amplitude encoding (±70) for sign/parity tasks,
biased span (70 + 40u) for general polynomial computing, never phase-only**; the
Ez pump channel is the largest capacity lever (Re-Im 30.3 → 61.0 of 125).

### 5. Task benchmarks and references

- [`train_balance_scale_nn.py`](../api/scripts/train_balance_scale_nn.md): the yardstick — logistic 0.861, identity MLP 0.866, sigmoid MLP 0.947 test accuracy.
- [`train_balance_scale_readout.py`](../api/scripts/train_balance_scale_readout.md): softmax-ridge readout on N random detectors; `--components Ex,Ey` excludes the pump-fed Ez channel.
- [`random_sigmoid_reference.py`](../api/characterization/random_sigmoid_reference.md): a 4 → 200 random sigmoid layer through the same harmonics and balance protocols.
- [`balance_nn_frequency_analysis.py`](../api/scripts/balance_nn_frequency_analysis.md): harmonics of the trained balance network's hidden layer.
- XOR: [`xor_linear_control.py`](../api/scripts/xor_linear_control.md), [`xor_signed_amp.py`](../api/scripts/xor_signed_amp.md), [`xor3_signed.py`](../api/scripts/xor3_signed.md) (hard-coded input path, see their pages).

## Gain designs: saturation and operating point

Saturable-gain reservoirs need their drive placed on the saturation knee:

1. **Calibrate saturation:** [`single_source_sweep.py`](../api/root/single_source_sweep.md) through [`slurm_sat4src_lips.sh`](../api/scripts/slurm-lips.md#slurm_sat4src_lipssh) / [`slurm_sat4src_gpu_lips.sh`](../api/scripts/slurm-lips.md#slurm_sat4src_gpu_lipssh); amp_sat = drive where the gain halves. Read saturation from the inversion burn, not only the output gain ratio (`RC - Project history`).
2. **Cross-saturation** (do channels share gain?): [`cross_sweep.py`](../api/root/cross_sweep.md) via [`slurm_cross_gpu_lips.sh`](../api/scripts/slurm-lips.md#slurm_cross_gpu_lipssh).
3. **Stationary operating point** without FDTD: [`i_sat_search.py`](../api/characterization/i_sat_search.md) (design04_4source: ≈ 1.8 $I_\text{sat}$ per strip).
4. **Validate the worst case** before a 1000-probe IPC array: one rung with all strips at the maximum drive, check populations stay positive (the `slurm_ipc_05d_*` headers).
5. Compare with an isotropic control: [`plot_saturation_compare.py`](../api/scripts/plot_saturation_compare.md), [`plot_nonlinearity_vs_amp.py`](../api/scripts/plot_nonlinearity_vs_amp.md), [`campaign_report.py`](../api/scripts/campaign_report.md) (04 LC vs 03b isotropic: nearly identical saturation, so the nonlinearity is the dye gain's).

## Polarization slices and dataset variants

- `component="Ey"` or `"Ex,Ey"` (`--component` in `plot_main.py`) keeps only those blocks of every output. On pumped designs this matters: the far field is ~42 % Ez, the pump re-radiated by the dye, which carries the opposite parity (measured on 05: Ez degree 2 3.00 with degrees 1 and 3 at 0; Ex/Ey degree 1 2.00, degree 3 3.97). Reading Ex,Ey instead of Ey moved the cavity's degree-2 IPC from 0.30 to 2.99. Sliced caches carry a tag (`_ExEy`) and sit next to the full-vector ones.
- `suffix="_a10"` makes every dataset name `<stem>_a10.npz` (e.g. `harmonics_a10.npz`), so one design can hold parallel dataset sets at different drives.

## Pitfalls

!!! warning "Read before quoting a number"
    1. **Feed complex fields, not $|E|^2$.** Squaring a linear two-tone response creates the whole order-2 set and kills the fundamentals: Method D then calls a linear device "NONLINEAR order 2". The same trap applies to IPC and Volterra. Generators store fields; a sensor that saves only $|E|^2$ (e.g. a near2far `E2`) destroys the information.
    2. **IPC totals are comparable only at a matched channel count *and* matched maximum degree.** The Validator chooses $k$ per dataset and hard-codes degree 3; `ipc_dambre.py` defaults to degree 5; `plot_ipc_by_drive.py` uses 5. The same data gave 19.05 (degree 3) and 25.60 (degree 5); two sensors looked 25.6 vs 41.9 at unmatched $k$ and agreed within 4 % at matched $k$. State $k$ and the degree with every total; for sensor comparisons plot IPC($k$).
    3. **`nonlinear_fraction` is a ratio.** Losing linear reconstructability raises it without adding nonlinear capacity; quote the absolute degree ≥ 2 capacity.
    4. **Too many channels for the probe count** makes in-sample IPC degenerate (the floor $2F/M$ exceeds 1 and zeroes everything). Keep $F\ll M$ (cap or PCA-reduce), or use the out-of-sample `ipc_dambre.py`.
    5. **Round-off directions are not capacity.** A provably linear dye-free design reported degree-3 capacity 11.83 from PCA directions at $10^{-15}$; the Validator now truncates at the numerical rank (0.19).
    6. **Uniform[−1, 1] i.i.d. inputs** are required for the Legendre targets to be orthonormal; other encodings (bias, phase) change the measure.
    7. **Affine is not linear in m1/n1/n2/n3.** These fits have no intercept; a network with a bias or a reservoir with a DC operating point reads as nonlinear (cached `05_linearNN`: $1-R^2$ 0.238). n5, n6 and n7 include a constant.
    8. **Held-out splits are mandatory** for $1-R^2$ and Volterra: with $n\le f_\text{in}$ an in-sample fit is exact.
    9. **Unchecked caches.** A cache written before fingerprinting (`6ee0136`) is replayed when its dataset is not on this machine; the Validator now prints an `UNCHECKED` warning for it. (The MODES cache was fingerprinted against the wrong file until `95fc2db`.)
    10. **Old reports omitted IPC for optical data**: `report()` prints `n6_field`/`n6_intensity` since `95fc2db`.
    11. **Per-task scratch tags** (`SIMPLESIM_SCRATCH_TAG`) are mandatory for parallel generation, otherwise tasks silently read each other's monitor files.
    12. **Corrupted datasets exist.** The "44 % THD / 34 % order-2 power" of 2026-07-30 came from 24/64 parts written during a code rollout; the parity contradiction exposed it. Check odd/even consistency before believing a spectrum.

See also [Known issues (analysis code)](../known-issues-analysis.md) and
[Tests and diagnostics](../tests.md).
