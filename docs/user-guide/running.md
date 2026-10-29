# Running

How to run each stage locally, on the smaug GPU boxes and on lips. The Slurm scripts in `scripts/` are documented in their own section; this page covers the environment they and the root launchers set up, and the commands for each stage.

!!! warning "Before any cluster run"
    - Code is edited in the Nextcloud checkout, committed, and **pulled** on the cluster clone. Every machine runs the same commit; the lips scripts print the commit of Reservoir, SimpleSim, LCrelax and GPUmeep into each log for provenance.
    - Relax the LC once before launching a dataset array (`python run.py <design> --relax-only`), otherwise every array task relaxes.
    - Give every concurrent process its own `SIMPLESIM_SCRATCH_TAG`.
    - Simulations run in the background (`nohup setsid …` or Slurm), never in a blocking terminal.

## Environment variables

| variable | used by | meaning |
|---|---|---|
| `SIMPLESIM_PATH` | `run._ensure_simplesim` (all scripts) | SimpleSim checkout (the directory that contains `simplesim/`); otherwise found by walking up from the repo, then `~/Nextcloud/Doktorski/Projects/SimpleSim/gitcode` |
| `GPUMEEP_PATH` | SimpleSim (GPUmeep backend), legacy scripts | `<GPUmeep>/src` |
| `PYTHONPATH` | LCrelax | the launchers put the LCrelax checkout **first** (`PYTHONPATH=$HOME/LCrelax`), because it ships helpers that other repos duplicate |
| `RESERVOIR_SOLVER` | [`open_reservoir`](../api/data_gen/gen_common.md#open_reservoir) | `meep` or `gpumeep`; overrides the JSON `solver` for dataset forwards |
| `SIMPLESIM_SCRATCH_TAG` | `open_reservoir` | output suffix of every dataset forward (default `fwd`); must differ between concurrent processes on one design |
| `JAX_PLATFORMS` | GPUmeep / JAX | `cuda,cpu` on GPUs, `cpu` on CPU nodes |
| `XLA_PYTHON_CLIENT_PREALLOCATE` | JAX | `false`: a second JAX job on the same GPU otherwise dies (cuSolver/OOM) |
| `JAX_COMPILATION_CACHE_DIR` | JAX (set by `_gen_common` if absent) | persistent compile cache, default `~/.cache/jax_compile`; on lips `/project/cerneziga/...` |
| `JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS`, `JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES` | JAX (set by `_gen_common`) | `1`, `0`: cache every compile |

The GPUmeep compile cache matters: GPUmeep compiles the whole FDTD as one `lax.scan`, and for heavy designs XLA took 20+ minutes. The persistent cache makes the first sample pay it once per machine (`_gen_common.py` comment). On lips, warm the cache with one task (`--array=0%1`) before the rest of an array.

## Python environments

| machine | env | note |
|---|---|---|
| workbox | `pmp` (`/home/ziga/miniforge3/envs/pmp/`) | jax + torch + nlopt + parallel MEEP |
| smaug1/2, Orion | `pmp` (`/home/cernez/micromamba/envs/pmp/`) | same; always call by absolute path (no conda on PATH) |
| lips F5-gpu (GH200, aarch64) | `opt` (`/project/cerneziga/micromamba/envs/opt/`) | aarch64 build |
| lips F5 (AMD zen-4, x86) | `pmp` (`/project/cerneziga/mamba_x86/envs/pmp/`) | x86 build; the aarch64 env gives "Exec format error" here |

Sources: "About servers" note (KnowledgeVault, Compute resources) and the launcher scripts.

## Stage 1–3: one design

```bash
# LC relax only (cache for every later run)
python run.py data/signal_modulation/05d_ampsweep --relax-only

# relax (cached) + FDTD + figures, GPUmeep
python run.py data/signal_modulation/05d_ampsweep --backend gpumeep

# a drive variant without editing the JSON (scalar override; see run.py gotchas)
python run.py <design> --backend gpumeep --signal-amp 20 --suffix a20

# figures from saved npz
python run.py <design> --plot
```

Without `--backend`, `run.py` runs the design's `"solver"` (or `RESERVOIR_SOLVER`) and prints which backend it uses; before commit `bfd2d81` it ran MEEP ([details](../api/root/run.md#gotchas)). MEEP with MPI: `mpirun -np <N> python run.py <design> --backend meep`.

Pump-only run of a gain design: [`_run_pumponly.py`](../api/root/run_pumponly.md).

## Stage 4: datasets

Every generator has the same modes ([`run_mode`](../api/data_gen/gen_common.md#run_mode)):

```bash
G=data_gen/generate_ipc_data.py
ARGS="--path data/signal_modulation/05d_ampsweep --n 1000 --scale 70 --components Ey"

python $G $ARGS --count                                   # number of work items
python $G $ARGS --index 17                                 # one item → part file
python $G $ARGS --batch 3 --batch_size 50 --skip_existing  # items 150..199
python $G $ARGS --assemble                                 # parts → datasets/ipc.npz
python $G $ARGS                                            # serial: all items, then assemble
```

The arguments that define the probe table (`--n`, `--seed`, `--scale`, `--offset`, `--encode`, …) must be identical in the compute and the assemble calls; `--assemble` writes `scale`/`encode` from its own arguments.

### Locally

Small 2D designs only (the workbox has little RAM; heavy jobs belong on smaug or lips). Run in the background:

```bash
setsid nohup python -u data_gen/generate_ipc_data.py $ARGS > ipc.log 2>&1 < /dev/null &
```

### smaug (RTX 4090, GPUmeep)

smaug is reached through Orion (`ssh -J cernez@orion-login03.of.fmf.uni-lj.si cernez@smaug2`); `/home/cernez` is the shared CephFS home seen by Orion, smaug1 and smaug2, and the run tree is `/home/cernez/resevoir`. There is no Slurm on smaug: processes are started detached. The root launchers set the environment:

```bash
cd ~/resevoir
bash _ampsweep_gpu_smaug.sh data/reservoir_types/block_iso_gain/02 "0.3,1,3,10,30" 0 5
bash _pumponly_smaug.sh data/reservoir_types/block_iso_gain/02 pumponly
```

See [root launchers](../api/root/launchers.md). The amplitude-sweep generator forces one strip, which a design with `sweep_sources` (the 05 family) rejects; sweep those with [`single_source_sweep.py`](../api/root/single_source_sweep.md). For other generators, copy their environment block:

```bash
export RESERVOIR_SOLVER=gpumeep GPUMEEP_PATH=$HOME/GPUmeep/src SIMPLESIM_PATH=$HOME/SimpleSim
export PYTHONPATH=$HOME/LCrelax JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
export SIMPLESIM_SCRATCH_TAG="ipc_$(hostname)"
nohup setsid $HOME/micromamba/envs/pmp/bin/python -u data_gen/generate_ipc_data.py $ARGS \
      --batch 0 --batch_size 50 --skip_existing > ipc_$(hostname).log 2>&1 < /dev/null &
```

Split one dataset across smaug1 and smaug2 with different `--batch` values (and different scratch tags), then assemble once from either host. For the real-scale design03c the notes record one sample per process, because eight accumulated samples OOM a 4090 (RC Chat Notes, 2026-09-02→07).

### lips (Slurm, F5 and F5-gpu)

| partition | hardware | engine | env |
|---|---|---|---|
| `F5-gpu` | GH200 (aarch64), 1 GPU per node | GPUmeep | `/project/cerneziga/micromamba/envs/opt` |
| `F5` | AMD zen-4, 128 cores | MEEP + MPI (`RESERVOIR_SOLVER=meep`) | `/project/cerneziga/mamba_x86/envs/pmp` |

Only these two partitions are used. All data and logs go to `/project/cerneziga/...`: the 100 GB `/home` quota silently killed two arrays on 2026-09-13 (the generators now drop the per-sample diagnostic monitors, see [`DROP_SENSOR_TYPES`](../api/data_gen/gen_common.md#module-constants)).

The scripts in `scripts/` set the environment, a per-task scratch tag and `--skip_existing`. The most recent pattern, from the header of `scripts/slurm_ipc_06_signed70_cpu.sh` (F5 CPU, MEEP):

```bash
cd /project/cerneziga/resevoir                    # run tree = SLURM_SUBMIT_DIR
sbatch --array=133-999%7 scripts/slurm_ipc_06_signed70_cpu.sh
# assemble (login node, x86 env):
/project/cerneziga/mamba_x86/envs/pmp/bin/python data_gen/generate_ipc_data.py \
    --path data/signal_modulation/06_recurrent_R01 --n 1000 --scale 70 \
    --out_sensor monitor_2 --components Ex,Ey,Ez \
    --out data/signal_modulation/06_recurrent_R01/datasets/ipc_signed70.npz --assemble
```

The generic GPU array `scripts/slurm_lips_array.sh <method> <design> [generator args]` runs one `--batch` of `BATCH_SIZE` items per task (`--export=ALL,BATCH_SIZE=50`); submit the first task alone (`--array=0%1`) to warm the JAX cache, then the rest.

Two script generations exist: the 2026-09 IPC scripts (`slurm_ipc_06_signed70_cpu.sh`, `slurm_ipc_comb_gpu.sh`) take the run tree from `SLURM_SUBMIT_DIR`; the older ones (including `slurm_lips_array.sh`) hard-code `/home/cerneziga/...`, which is write-locked since 2026-09-13. Check the header before submitting; the exact command of each recorded campaign is in its script header.

Recorded cost: one 05b sample on an F5 CPU node (128 MPI ranks) took ~4 min, of which the FDTD was ~37 s (RC Project history, 2026-08-04); 05-family samples on F5-gpu took ~200 s per run (memory note `project_05_reservoir_operating_point`).

Large assemblies over the workbox sshfs mount can use [`assemble_stream.py`](../api/data_gen/assemble_stream.md) (streams parts, can skip `pop_` traces); pass the generator's `--components` (and `--offset`/`--encode`/`--out_sensor` if not default) again.

### Orion (MEEP, CPU)

`scripts/slurm_char_array.sh` is the Orion array script (one full node per task, `RESERVOIR_SOLVER=meep`, `JAX_PLATFORMS=cpu`, per-task scratch tag). Its header has the two-step usage (count + `sbatch --array`, then `--assemble`). MEEP runs do not share nodes well: packing several small-core MPI jobs on one node caused PMI-init failures and ~20–26× slowdowns (RC Chat Notes).

## Stage 5: training and tasks

All NumPy/PyTorch, no FDTD. Run on the workbox or smaug:

```bash
python fun_training.py --path data/NN_data/2_normal_model_mnist --path_T data/NN_data/2_T_model_mnist
python train_xor_ipc.py --npz <design>/datasets/ipc.npz --strips 0 1 --features amplitude
python analysis_T/memory_curve.py --base data/memory_testing --washout 8
```

`fun_training.py` on MNIST loads the full `(101520, 196)` complex T-matrices (~3 × 318 MB) plus 70 000 samples; it needs a few GB of RAM.

## Monitoring

- The generators print `[gen] batch B: i/n (idx k/N)` per item; count the part files to follow an array: `ls <out>.npz.parts | wc -l`.
- A stalled array can look slow: histogram the part modification times per hour before trusting a rate (RC Code structure, dataset disk hygiene).
- [`_overnight_watch.sh`](../api/root/launchers.md#_overnight_watchsh) is an example watcher (prints only on completion, stall or failure).
