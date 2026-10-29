# Slurm scripts for lips

The `scripts/slurm_*_lips.sh`, `scripts/slurm_ipc_*.sh`, `scripts/lips_*.sh`
files submit work to **lips** (IJS). Each is a self-contained `sbatch` script:
`#SBATCH` header, environment, one call into the repo
([`run.py`](../root/run.md), a [`data_gen/generate_*`](../data_gen/generate_ipc_data.md)
generator, [`cross_sweep.py`](../root/cross_sweep.md) or
[`single_source_sweep.py`](../root/single_source_sweep.md)).

!!! warning "Rules written into the scripts"
    - **Partitions:** only `F5` and `F5-gpu` (user rule, 2026-08-24; repeated in most headers). [`slurm_lips_array.sh`](#slurm_lips_arraysh) still suggests `--partition=grace` in a comment — do not use it.
    - **Who submits:** most headers say "the user submits; never sbatch from the assistant".
    - **Git:** pull only from the workbox through the sshfs mount, never on lips.
    - **Scratch:** every array task sets its own `SIMPLESIM_SCRATCH_TAG`, otherwise concurrent tasks overwrite each other's monitor `.npz` between `run()` and the read-back and silently swap results.
    - **Storage:** since 2026-09-13 the run tree belongs on `/project` (the `/home` quota killed arrays); the newest scripts take the run tree from `SLURM_SUBMIT_DIR` and do a real write test.

## Hardware and environments

| partition | nodes | hardware (as recorded in the headers) | Python env | solver |
|---|---|---|---|---|
| `F5-gpu` | h01, h02 | 1 × GH200 each, **aarch64** | `/project/cerneziga/micromamba/envs/opt/bin/python` | gpumeep (`RESERVOIR_SOLVER=gpumeep`) |
| `F5` | f02–f07 | AMD zen-4 **x86_64**, 2 × 32 cores × 2 threads = 128 threads, 750 GB, no GPU | `/project/cerneziga/mamba_x86/envs/pmp/bin/python` (+ its `mpirun`) | MEEP, MPI (`RESERVOIR_SOLVER=meep`) |

The two envs are not interchangeable ("Exec format error"); login-node helpers
(`--count`, `--assemble`) need the x86 env. Common GPU settings:
`JAX_PLATFORMS=cuda,cpu`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`,
`XLA_PYTHON_CLIENT_ALLOCATOR=platform`, a persistent JAX compile cache on
`/project` (`.jax_cache` or `jax_compile_cache`; gpumeep compiles the whole FDTD
as one `lax.scan`, measured 2696 s per forward without a cache, of which the FDTD
was ~40 s). Common CPU settings: `JAX_PLATFORMS=cpu`, one thread per rank
(`OMP_NUM_THREADS=1`, `MKL_…`, `OPENBLAS_…`, `XLA_FLAGS=--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1`;
measured 2026-07-15: 64 ranks × 64 JAX threads slowed each evaluation from 5 s to
66–110 s). LCrelax goes first on `PYTHONPATH` (repo root, not `src/`), because
SimpleSim's `lc_block` imports `src.class_meep_blocks` for any `reservoir`
object, isotropic or not.

## Summary

| script | partition | resources | runs | outputs |
|---|---|---|---|---|
| [`slurm_lips_run.sh`](#slurm_lips_runsh) | F5-gpu | 72 CPU, 100G, 4 h | `run.py <design> --backend gpumeep [args]` | design's `simulation_gpumeep/` |
| [`slurm_run_cpu_lips.sh`](#slurm_run_cpu_lipssh) | F5 | 64 tasks, 700G, 12 h | `mpirun run.py <design> --backend meep [args]` | `simulation_meep/` |
| [`slurm_lips_array.sh`](#slurm_lips_arraysh) | F5-gpu | 72 CPU, 100G, 2 d | any generator, one block/sample per task | `<dataset>.npz.parts/` |
| [`slurm_lips_cpu.sh`](#slurm_lips_cpush) | F5 | 128 tasks/node, 700G, 2 d | any generator under MPI MEEP | parts |
| [`lips_build_pmp_env.sh`](#lips_build_pmp_envsh) | F5 | 4 tasks, 32G, 2 h | builds the x86 MEEP env | `/project/cerneziga/mamba_x86/envs/pmp` |
| [`lips_add_pkg.sh`](#lips_add_pkgsh) | F5 | 2 tasks, 16G, 30 min | installs packages into that env | — |
| [`slurm_ipc_lips.sh`](#slurm_ipc_lipssh) | F5-gpu | 16 CPU, 96G, 2 h | IPC, `res_sigmoid_gate`, 1000 × scale 30 | `ipc.npz.parts` |
| [`slurm_ipc_comb_gpu.sh`](#slurm_ipc_comb_gpush) | F5-gpu | 16 CPU, 96G, 2 h | IPC on comb wavelength channels, 1000 × 35 | `ipc_wl.npz` parts |
| [`slurm_ipc_05d_s110.sh`](#slurm_ipc_05d_s110sh) | F5-gpu | 16 CPU, 96G, 2 h | IPC 05d, scale 110 | `ipc_s110.npz` parts |
| [`slurm_ipc_05d_phase_cpu.sh`](#slurm_ipc_05d_phase_cpush) | F5 | 64 tasks, 700G, 24 h | IPC 05d, phase encoding, 40 × 25 | `ipc_phase110.npz` parts |
| [`slurm_ipc_05d_span30110.sh`](#slurm_ipc_05d_span30110sh) | F5 | 64 tasks, 700G, 2 h | IPC 05d, amp 70 + 40u | `ipc_span30_110.npz` parts |
| [`slurm_ipc_06_signed70_cpu.sh`](#slurm_ipc_06_signed70_cpush) | F5 | 64 tasks, 700G, 2 h | IPC 06_recurrent_R01, signed ±70 | `ipc_signed70.npz` parts |
| [`slurm_cross_gpu_lips.sh`](#slurm_cross_gpu_lipssh) | F5-gpu | 16 CPU, 64G, 3 h | `cross_sweep.py`, one level per task | design's monitors |
| [`slurm_cross_cpu_lips.sh`](#slurm_cross_cpu_lipssh) | F5 | 64 tasks, 700G, 12 h | MEEP twin of the cross sweep | `cross_meep_s<strip>_L<level>.npz` |
| [`slurm_sat4src_lips.sh`](#slurm_sat4src_lipssh) | F5 | 64 tasks, 700G, 1 d | `single_source_sweep.py`, one level per task | `sat4src_<idx>.npz` |
| [`slurm_sat4src_gpu_lips.sh`](#slurm_sat4src_gpu_lipssh) | F5-gpu | 16 CPU, 64G, 6 h | same, gpumeep | `sat4src_L<level>.npz` |
| [`slurm_sigmod01_lips.sh`](#slurm_sigmod01_lipssh) | F5-gpu | 16 CPU, 96G, 4 h | `run.py design01 --signal-amp` | `*_a<amp>` outputs |
| [`slurm_sigmod03_lips.sh`](#slurm_sigmod03_lipssh) | F5-gpu | 16 CPU, 128G, 12 h | `run.py design03_realscale --signal-amp` | `*_a<amp>` |
| [`slurm_sigmod03b_spread_lips.sh`](#slurm_sigmod03b_spread_lipssh) | F5-gpu | 16 CPU, 128G, 12 h | single-strip spread + figure | `*_onestrip_a<amp>`, PNG |
| [`slurm_twotone_lips.sh`](#slurm_twotone_lipssh) | F5-gpu | 16 CPU, 96G, 6 h | `run.py design01b_twotone --tone-amp` | `*_p<peak>` |
| [`slurm_sweep64_lips.sh`](#slurm_sweep64_lipssh) | F5-gpu | 16 CPU, 96G, 8 h | harmonics, design01c, 8 per task | `harmonics.npz` parts |
| [`slurm_sweep64_03c_lips.sh`](#slurm_sweep64_03c_lipssh) | F5-gpu | 16 CPU, 64G, 3 h | harmonics, design03c, 1 per task | parts |
| [`slurm_sweep64_03d_lips.sh`](#slurm_sweep64_03d_lipssh) | F5-gpu | 16 CPU, 64G, 3 h | harmonics, design03d, 1 per task | parts |
| [`slurm_sweep64_03c_assemble_lips.sh`](#slurm_sweep64_03c_assemble_lipssh) | F5 | 4 CPU, 32G, 30 min | `--assemble` of design03c | `harmonics.npz` |

Logs go to `/project/cerneziga/reservoir_runs/logs/` (older scripts:
`/project/cerneziga/reservoir_runs/`). Create the directory before the first submission.

## General runners

### `slurm_lips_run.sh`

One plain `run.py` on a GPU node: relax (or load the LC cache) + FDTD + plots.

```bash
sbatch scripts/slurm_lips_run.sh <design_dir> [run.py args…]
sbatch scripts/slurm_lips_run.sh <design> --relax-only
sbatch scripts/slurm_lips_run.sh <design> --empty
sbatch scripts/slurm_lips_run.sh <design> --backend meep   # appended after --backend gpumeep
```

`F5-gpu`, `--gres=gpu:1 --cpus-per-task=72 --mem=100G --time=4:00:00`, log
`slurm_run_%j.log`. Code `/home/cerneziga/resevoir`; `SIMPLESIM_SCRATCH_TAG=run<jobid>`.
Prints the GPU name and the `git log -1` of the reservoir, SimpleSim, LCrelax and
GPUmeep checkouts (provenance; the dye/gain update path changed on 2026-08-04).
The header notes that both GPU nodes were down on 2026-08-04.

### `slurm_run_cpu_lips.sh`

CPU counterpart for 3D designs that need native MEEP features (3D near2far) or
exceed GPU memory.

```bash
sbatch scripts/slurm_run_cpu_lips.sh data/prism_reservoir/3d_cyl_lens_test [run.py args…]
```

`F5`, `--ntasks-per-node=64 --mem=700G --time=12:00:00`. `PY=${RES_PY:-…mamba_x86/envs/pmp/bin/python}`,
`MPI=${RES_MPI:-<python dir>/mpirun}`; runs
`$MPI -np ${SLURM_NTASKS:-64} $PY -u run.py <design> --backend meep "$@"` from
`/home/cerneziga/resevoir`.

### `slurm_lips_array.sh`

GPUmeep data generation, one contiguous block of samples per array task.

```bash
sbatch --array=0%1    --export=ALL,BATCH_SIZE=50 scripts/slurm_lips_array.sh \
    ipc /project/cerneziga/reservoir_runs/reservoir_types/res_lc_gain/05b \
    --n 1000 --scale 50 --out_sensor n2f_map --components Ex,Ey,Ez
sbatch --array=1-19%2 --export=ALL,BATCH_SIZE=50 scripts/slurm_lips_array.sh …   # same args
```

Arguments: `<method> <design_dir> [generator args]`, method one of
`superposition | harmonics | ampsweep | ipc | gr | balance` →
`data_gen/generate_{superposition,harmonics,amplitude_sweep,ipc,gr,balance_scale}_data.py`.
With `BATCH_SIZE` exported: `--batch $SLURM_ARRAY_TASK_ID --batch_size $BATCH_SIZE`;
otherwise `--index $SLURM_ARRAY_TASK_ID`. Always `--skip_existing`. Submit the
first task alone (`%1`) to warm the shared JAX cache. `F5-gpu`, 72 CPU, 100G, 2 days.

The header records that GPUmeep on lips was 16 commits behind canonical on
2026-08-04 (two of them change the gain update), and says the script had never
been executed on a lips GPU at the time of writing; later scripts state gpumeep
runs in the `opt` env (verified 2026-07-29).

### `slurm_lips_cpu.sh`

MEEP data generation on the F5 CPU nodes, one node per array task.

```bash
sbatch --array=0-7%6 --export=ALL,BATCH_SIZE=50 scripts/slurm_lips_cpu.sh \
    ipc /project/cerneziga/reservoir_runs/05_cav_4src \
    --n 400 --scale 10 --out_sensor n2f_map --components Ex,Ey,Ez
```

Same method table and `BATCH_SIZE`/`--index` logic as above, under
`$MPI -np ${SLURM_NTASKS:-64}`. Header: `--ntasks-per-node=128`
(comment: "64 was leaving half the machine idle", 2026-08-04), `--mem=700G`,
2 days, log `slurm_cpu_%A_%a.log`. The long comment further down argues for 64
ranks on the 64 physical cores (FDTD is memory-bandwidth bound; smaug: 7 ranks
0.0338 s/step, 14 ranks 0.0153). It also records why [`data_gen/_gen_common.py`](../data_gen/gen_common.md)
needs commit `991386d` (MEEP writes outputs only on the master rank; without
the fix non-master ranks raised `FileNotFoundError` and the job deadlocked).
Exits early if the x86 python or its `mpirun` is missing.

### `lips_build_pmp_env.sh`

Builds the x86_64 MEEP env on an F5 node (it must run there so micromamba and
every package resolve for x86).

```bash
sbatch scripts/lips_build_pmp_env.sh
```

Fetches an x86 `micromamba` into `/project/cerneziga/micromamba-x86` if missing;
creates `/project/cerneziga/mamba_x86/envs/pmp` from conda-forge with
`python=3.11 "pymeep=*=mpi_mpich_*" mpich numpy scipy h5py matplotlib nlopt`, then
`pip install "jax[cpu]"`; verifies imports, prints versions and runs
`mpirun -np 4` expecting "rank i of 4". The MPI build matters: with a serial
pymeep `mpirun -np 64` runs 64 independent copies, writes plausible output and
is 64× slower. Ends by printing the `RES_PY` / `RES_MPI` exports.

### `lips_add_pkg.sh`

```bash
sbatch scripts/lips_add_pkg.sh nlopt [more packages…]
```

`micromamba install -y -p …/envs/pmp -c conda-forge <packages>` on an F5 node,
then imports `numpy scipy matplotlib h5py jax meep nlopt` and exits 1 if any is
missing.

## IPC datasets

All write raw complex field parts (`--out_sensor monitor_2 --components Ex,Ey,Ez`,
readout applied only at assembly) with `--skip_existing --index $SLURM_ARRAY_TASK_ID`
unless noted, and print the assembly command in their header. Assembly runs on
the login node with the x86 env, e.g.

```bash
/project/cerneziga/mamba_x86/envs/pmp/bin/python data_gen/generate_ipc_data.py \
    --path data/signal_modulation/05d_ampsweep --n 1000 --scale 110 \
    --out_sensor monitor_2 --components Ex,Ey,Ez \
    --out data/signal_modulation/05d_ampsweep/datasets/ipc_s110.npz --assemble
```

### `slurm_ipc_lips.sh`

`res_sigmoid_gate`, `--n 1000 --scale 30 --n_sources 4`, `sbatch --array=0-999%2`.
GPU because the 19i-b element uses per-transition dipole orientations, which
SimpleSim's MEEP backend refuses. Scale 30 puts the mean total input power
between the decision knee $S_\text{in}=6.3\times10^5$ and the ON crossing
$4.4\times10^6$ of the measured sigmoid.

### `slurm_ipc_comb_gpu.sh`

Wavelength channels of `data/frequency_modulation/01_4tone_comb`: tone $i$
driven at `35·u_i` (negative = π phase), readout = 61 comb-aligned bins ×
exit line. `--n 1000 --scale 35 --out …/ipc_wl.npz`. Run 24000 (window
4000–24000 = 2 beat periods of $1/\Delta f$ = 10000), ~12.6 min/sample on a
GH200, 1000 samples at `%2` ≈ 4.4 days. Run tree from `SLURM_SUBMIT_DIR` with a
write test; sibling checkouts found by `_find_sib` (`<run tree>/../<Repo>`,
`…/code/<Repo>`, `/project/cerneziga/code/<Repo>`, `/home/cerneziga/<Repo>`).

### `slurm_ipc_05d_s110.sh`

05d at drive scale 110, same 1000 probes (same seed) as the scale-70 set, so the
capacity difference is the medium's nonlinearity growing. Validate first with one
rung of `slurm_sat4src_gpu_lips.sh … 110`. `sbatch --array=0-999%2`.

### `slurm_ipc_05d_phase_cpu.sh`

05d phase encoding, `--scale 110 --encode phase` ($u\to110\,e^{i\pi u/2}$),
MEEP on F5 because gpumeep CW sources drop the phase of a complex amplitude
(MEEP verified 2026-09-10: relative-phase-π sources cancel to 6e-17). Batched:
`BATCH_SIZE=25`, `sbatch --array=0-39`, `--batch` instead of `--index`, 24 h.

### `slurm_ipc_05d_span30110.sh`

05d with amplitude $70+40u$ (30–110 per strip, `--scale 40 --offset 70`),
biased at the saturation knee (amp_sat 73) so the parity symmetry
$u\to-u$ is broken. F5 MEEP (gpumeep/MEEP cross-validated 0.3 % on 05d).

The SUBMIT line in its header named `slurm_ipc_05d_s110.sh` (copy-paste)
until commit `7b2a62f`; it now names this script.

### `slurm_ipc_06_signed70_cpu.sh`

`06_recurrent_R01` (05d + R ≈ 0.09 exit mirror), signed ±70, same probes as
05d. `cd /project/cerneziga/resevoir && sbatch --array=133-999%7 …` (the first
array died at task 133 on the `/home` quota). Run tree from `SLURM_SUBMIT_DIR`.
Its log banner said "ipc 05d span30-110" (copied text) until `7b2a62f`.

## Saturation and cross-saturation

### `slurm_cross_gpu_lips.sh`

Cross-saturation: one strip swept over a ladder while the others sit fixed at
the knee; if the fixed channels respond, channels share gain.

```bash
sbatch --array=0-6%2 scripts/slurm_cross_gpu_lips.sh [design] [ladder] [fixed] [strip]
```

Positional defaults: `data/signal_modulation/05b_ampsweep`,
`0,10,30,50,70,90,120`, `70`, `2`. The array size must match the ladder length.
Runs `cross_sweep.py --path D --strip S --level L --fixed F`.

### `slurm_cross_cpu_lips.sh`

MEEP twin for backend cross-validation, same positional arguments,
`sbatch --array=0-6`; output `$D/datasets/cross_meep_s<strip>_L<level>.npz`,
scratch tags `crosscpu_*`. The header expects gpumeep 2D TE within ~2 % RMS of MEEP.

### `slurm_sat4src_lips.sh`

All four strips at the same amplitude via `single_source_sweep.py`, settled gain
over DFT 6000–10000; the 4-source saturation amplitude is where the gain halves.
Ladder fixed in the script: `0.01 0.035 0.1 0.35 1` (brackets the 0.035 estimate).

```bash
sbatch --array=0-4 scripts/slurm_sat4src_lips.sh data/signal_modulation/design04_4source_fast
/project/cerneziga/mamba_x86/envs/pmp/bin/python single_source_sweep.py \
    --path data/signal_modulation/design04_4source_fast --assemble
```

Default design `design04_4source`; output `$D/datasets/sat4src_<idx>.npz`,
assembled to `single_source_sweep.npz` (`levels`, `out_norm`, `gain`).

### `slurm_sat4src_gpu_lips.sh`

Same on the GPUs. Positional `[design] [ladder]`, defaults
`data/signal_modulation/05_ampsweep` and `0.3,1,3,10,30,80` (6 levels →
`--array=0-5%2`; the header's "once all 5 finish" predates the sixth level).
Output `sat4src_L<level>.npz` (level-named, so reruns never clobber). gpumeep
ignores `rate_32`; for recharge designs use the MEEP script.

## Signal-modulation pilots

All call `run.py <design> --backend gpumeep` with an amplitude override and a
`--suffix`, one amplitude per array task.

### `slurm_sigmod01_lips.sh`

`data/signal_modulation/design01`, `AMPS=(1 5 15 22 32 46 68 100 160 250)`,
`--signal-amp $AMP --suffix a$AMP`, `sbatch --array=0-9%2`. Run 6000 t.u. so the
settling time can be read from `snap_point`. (The header's first line still says
"3 signal amplitudes".) Records that arrays 29721821/29721842 died with
`ModuleNotFoundError` before LCrelax was put on `PYTHONPATH`.

### `slurm_sigmod03_lips.sh`

`data/signal_modulation/design03_realscale` (1 at.% Nd:YAG, 600 µm),
`AMPS=(3 10 30 55 100 175 300 450 700)`. SGMA is 30× smaller than design01, so
the same saturation needs √30 ≈ 5.48× the field: predicted knee 55–550, ceiling
~440. amp 3 should give small-signal gain $e^{2.32}\approx10.2\times$. Cost:
606 × 32 µm at resolution 20 = 7.8 M cells × 400k steps ≈ 3.1e12 cell-steps per
task; submit `--array=0` first and read the wall time. Memory note: populations go
negative at 450 and diverge at 700.

### `slurm_sigmod03b_spread_lips.sh`

`data/signal_modulation/design03b_strips`, only `source_1` driven,
`AMPS=(3 55 219)`, `--suffix onestrip_a$AMP`; afterwards
`plotting/plot_strip_spread.py <design> <design>/figures/strip_spread_a<amp>.png onestrip_a<amp>`
(non-fatal). Test: the five overlap ratios should land near design01d's
0.002 / 0.150 / 0.575 / 0.478 / 0.175. Field map ~370 MB per task.

### `slurm_twotone_lips.sh`

`data/signal_modulation/design01b_twotone`, per-tone `AMPS=(1.25 2.5 5 10 20 40)`
(beat peaks 2.5 … 80; 80 is the agreed ceiling, drive 100 gave level3 = −0.40),
`--tone-amp $AMP --suffix p<peak>`. 18000 t.u. so the 159 GHz gain line resolves
the tone spacing: $\Delta f\cdot T = 4.2$ with DFT 2000–18000. Read out with
`plotting/plot_twotone_spectrum.py` (Hann-windowed FFT of `snap_point`).

## 64-pair harmonic sweeps

The established method-D protocol on the signal-modulation designs: 64 static
CW runs, `source_1` at $\cos(3t_j)$ and `source_2` at $\cos(5t_j)$, DFT at the
1.064 µm bin (linear: bins 3 and 5 only).

### `slurm_sweep64_lips.sh`

`design01c_sweep64`, `--tones 3,5 --channels 0,1 --n_t 64 --amps 40,40 --components Ey,Ez`,
`BATCH_SIZE=8` per task, `sbatch --array=0-7%2`. Assemble with `--assemble`
(same tone args), read out with `plotting/plot_sweep64_harmonics.py`.

### `slurm_sweep64_03c_lips.sh`

`design03c_sweep64` at `--amps 20,20`, one sample per task
(`--batch $IDX --batch_size 1`, ~40 min on a GH200), `sbatch --array=0-63%4`.
One process per sample because 8 accumulated samples fragmented a 24 GB 4090
(single run peaks ~9 GB). 31 samples were copied from the smaugs and are skipped.

### `slurm_sweep64_03d_lips.sh`

`design03d_sweep64`, matched-drive rerun at `--amps 50,50`, all 64 fresh.

### `slurm_sweep64_03c_assemble_lips.sh`

CPU-only assembly of design03c's 64 parts into `harmonics.npz`:

```bash
sbatch --dependency=afterok:<ARRAY_JOBID> scripts/slurm_sweep64_03c_assemble_lips.sh
```

Uses the `opt` python on an F5 (x86) node — the header of
[`slurm_lips_cpu.sh`](#slurm_lips_cpush) says that env is aarch64 and cannot run
there, so this script would fail with "Exec format error" as written (not tested here).
