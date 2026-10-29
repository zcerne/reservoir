# Shell queues for smaug and the workbox

Plain `bash` queues (no Slurm) used on the smaug GPU boxes, their CPUs and the
workbox, mostly for the 2026-07-28 overnight nonlinearity/capacity campaign on
`data/lasing_testing/04_adding_LC` (LC) and `03b_isotropic_ds` (isotropic
control), and the later 4-source and sweep64 runs. Each calls a
[`data_gen/generate_*`](../data_gen/generate_ipc_data.md) generator with
`--skip_existing`, so a queue can be restarted at any time. `/home/cernez` on
smaug is the same NFS as `/home/ziga/Orion` on the workbox, so one copy serves
every host. Run them under `nohup`/`tmux` in the background.

| script | host | does |
|---|---|---|
| [`_overnight_lib.sh`](#_overnight_libsh) | sourced | env + helpers `wait_slot`, `wait_file`, `read_amps`, `banner` |
| [`overnight_smaug1.sh`](#overnight_smaug1sh) | smaug1 GPU | 03b amp sweep, then harmonics at two chosen amps for 04 and 03b, then 03b IPC reverse filler |
| [`overnight_smaug2.sh`](#overnight_smaug2sh) | smaug2 GPU | 03b superposition, then 03b IPC batches 0–3 |
| [`overnight_meepcpu.sh`](#overnight_meepcpush) | smaug1 CPU | 03b IPC batch 7 with MEEP, 8 ranks |
| [`overnight_workbox.sh`](#overnight_workboxsh) | workbox A1000 | 03b IPC batch 6 |
| [`resume_04.sh`](#resume_04sh) | smaug1 / smaug2 | resumes the design-04 jobs |
| [`cpu_ipc_worker.sh`](#cpu_ipc_workersh) | smaug CPU | one MEEP IPC batch for any design |
| [`capacity_4src.sh`](#capacity_4srcsh) | any GPU host | 4-source IPC, roles a–d |
| [`balance_scale_run.sh`](#balance_scale_runsh) | any GPU host | Balance Scale task set, roles a/b |
| [`_sweep64_03c_smaug.sh`](#_sweep64_03c_smaugsh) | smaug 4090s | design03c 64-pair sweep, one sample per process |

## `_overnight_lib.sh`

Sourced by the queues. Sets `PY=${PY:-$HOME/micromamba/envs/pmp/bin/python}`,
`SIMPLESIM_PATH=${…:-$HOME/SimpleSim}`, `GPUMEEP_PATH=${…:-$HOME/GPUmeep/src}`,
`XLA_PYTHON_CLIENT_PREALLOCATE=false` (the first JAX job otherwise grabs ~75 % of
VRAM and later ones die), `XLA_PYTHON_CLIENT_ALLOCATOR=platform`, and
`D04=data/lasing_testing/04_adding_LC`, `D03=data/lasing_testing/03b_isotropic_ds`,
`AMPFILE=$HOME/resevoir/scripts/chosen_amps.txt`.

| function | what it does |
|---|---|
| `wait_slot [N=3]` | blocks (60 s polls) until fewer than `N` CUDA processes hold ≥ 800 MiB (`nvidia-smi --query-compute-apps`). The 800 MiB bar ignores display servers and strays (a 386 MiB process once wedged a queue). |
| `wait_file PATH` | blocks until `PATH` exists |
| `read_amps` | `cat $AMPFILE` — the two chosen harmonics amplitudes |
| `banner TEXT` | `=== [HH:MM:SS] TEXT ===` |

!!! note
    `chosen_amps.txt` is not in the repository; `overnight_smaug1.sh` waits
    for it forever until someone writes two numbers into it.

## `overnight_smaug1.sh`

`cd $HOME/resevoir`, scratch tag `ov1`, `JAX_PLATFORMS=cuda,cpu`.

1. 03b amp sweep: `generate_amplitude_sweep_data.py --levels 1,10,30,50,100,200,400 --n_probes 3 --out_sensor n2f_map --components Ex,Ey,Ez`;
2. wait for `chosen_amps.txt`; for each amp `A`: 04 harmonics `--out $D04/datasets/harmonics_amp${A}.npz --tones 3,5 --channels 0,1 --n_t 64 --amps A,A`;
3. 03b harmonics at amp 10 (baseline matching 04), then at both chosen amps;
4. 03b IPC `--n 400 --scale 10 --reverse` (filler for what the batch workers missed).

Each step waits for `wait_slot 3`.

## `overnight_smaug2.sh`

Scratch tag `ov2`. 03b superposition `--n_base 8 --n_trials 40 --scale 10`, then
03b IPC batches 0–3 (`--n 400 --scale 10 --batch B --batch_size 50`).

## `overnight_meepcpu.sh`

smaug1 CPUs alongside the GPU queues: `RESERVOIR_SOLVER=meep JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=`,
`mpirun -np 8` on 03b IPC batch 7. Scratch tag `ovcpu`.

## `overnight_workbox.sh`

`cd /home/ziga/Orion/resevoir`, Orion copies of SimpleSim/GPUmeep, scratch tag
`ovwb`, 03b IPC batch 6 on the A1000 (~5× slower than a 4090).

## `resume_04.sh`

```bash
bash scripts/resume_04.sh smaug1    # 04 amp sweep (finish), then 04 IPC reverse filler
bash scripts/resume_04.sh smaug2    # 04 IPC batches 0–4
```

Restarts the design-04 jobs launched before the no-preallocate rule (the amp
sweep had OOMed at part 16/21). Uses `wait_slot 4`; scratch tags `r04a`/`r04b`.

## `cpu_ipc_worker.sh`

```bash
bash scripts/cpu_ipc_worker.sh <design under data/lasing_testing> <batch> [batch_size=50] [ranks=8]
```

MEEP IPC batch (`--n 400 --scale 10 --out_sensor n2f_map --components Ex,Ey,Ez`)
on the smaug CPUs to free the GPUs; scratch tag `cpu_<design>_b<batch>`.

## `capacity_4src.sh`

```bash
bash scripts/capacity_4src.sh a|b|c|d
```

4-source IPC (`--n 400 --scale 10`): `a` = `04_LC_4src` batches 0–3, `b` =
`04_LC_4src` reverse, `c` = `03b_iso_4src` batches 0–3, `d` = `03b_iso_4src`
reverse. Forward and reverse workers meet in the middle; `--skip_existing` keeps
the overlap free. `wait_slot 4`.

## `balance_scale_run.sh`

```bash
bash scripts/balance_scale_run.sh a|b [design=04_LC_4src]
```

Balance Scale task set (625 samples, whole far-field map,
`generate_balance_scale_data.py --out_sensor n2f_map --components Ex,Ey,Ez`):
`a` runs batches 0–6 of 50, `b` the reverse filler.

## `_sweep64_03c_smaug.sh`

```bash
bash scripts/_sweep64_03c_smaug.sh 0 31      # smaug2: samples 0–31
bash scripts/_sweep64_03c_smaug.sh 32 63     # smaug1: samples 32–63
bash scripts/_sweep64_03c_smaug.sh assemble  # once both are done
```

design03c 64-pair cross sweep at real scale (`--tones 3,5 --channels 0,1 --n_t 64 --amps 20,20`),
**one sample per python process** (`--batch j --batch_size 1`): the 12120 × 640
fp64 grid is marginal in 24 GB and 8 samples in one process died after ~5 h with
`RESOURCE_EXHAUSTED` (2026-09-04). Up to 2 attempts per sample, 20 s apart; the
loop runs detached (`nohup setsid`) and logs to
`sweep64_03c_<host>_<first>.log`, ending with `SWEEP64_03C_EXIT=<fails> WALL=<s>`.
A persistent JAX compile cache (`$HOME/.cache/jax_compile`) lets processes 2+
skip compilation.
