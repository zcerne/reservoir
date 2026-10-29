# Root shell launchers

Three bash scripts in the repo root. Two start detached runs on a smaug RTX 4090 (GPUmeep); one watches overnight dataset arrays. The Slurm launchers for lips and Orion live in `scripts/` and are documented with the scripts.

All three hard-code the run tree `$HOME/resevoir` (sic) and the `pmp` micromamba env, which matches the smaug/Orion CephFS layout (`/home/cernez/resevoir`, `/home/cernez/micromamba/envs/pmp`). See [Running](../../user-guide/running.md).

## `_ampsweep_gpu_smaug.sh`

```bash
bash _ampsweep_gpu_smaug.sh <design> "<levels>" [<batch> [<batch_size>]]
bash _ampsweep_gpu_smaug.sh <design> "<levels>" assemble
```

Runs [`data_gen/generate_amplitude_sweep_data.py`](../data_gen/generate_amplitude_sweep_data.md) on one smaug GPU. One process per host runs a whole block of levels, because GPUmeep compiles the FDTD once per process and reuses it for every level.

| argument | default | meaning |
|---|---|---|
| `$1` DESIGN | required | design path relative to `$HOME/resevoir` |
| `$2` LEVELS | required | comma-separated drive levels |
| `$3` BATCH | empty | batch id → `--batch $3 --batch_size $4`; the literal `assemble` runs `--assemble` in the foreground and exits |
| `$4` BSIZE | `5` | items per batch |

Optional environment:

| variable | effect |
|---|---|
| `N2FLAM` | passed as `--n2f_lam` (e.g. `all` puts the whole near2far comb in `output`; unset keeps the generator default 0.55) |
| `OUTNAME` | `--out $DESIGN/datasets/$OUTNAME` |

Fixed generator arguments: `--n_probes 1 --out_sensor n2f_map --components Ex,Ey,Ez`, plus `--skip_existing` for compute runs (so a killed or re-split run recomputes nothing).

Environment it sets: `RESERVOIR_SOLVER=gpumeep`, `GPUMEEP_PATH=$HOME/GPUmeep/src`, `SIMPLESIM_PATH=$HOME/SimpleSim`, `PYTHONPATH=$HOME/LCrelax`, `JAX_PLATFORMS=cuda,cpu`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`, and `SIMPLESIM_SCRATCH_TAG=asw_<hostname>_<design basename>`. The host name is in the tag because `/home` is one shared filesystem; without it two hosts would write the same scratch monitor npz.

Compute runs are started with `nohup setsid ... &`, log to `$HOME/resevoir/ampsweep_gpu_<design basename>_<hostname>.log`, and the script returns after 2 s.

Two-host split, from the header:

```bash
bash _ampsweep_gpu_smaug.sh <design> "<levels>" 0 5     # on smaug2 -> items 0-4
bash _ampsweep_gpu_smaug.sh <design> "<levels>" 1 5     # on smaug1 -> items 5-8
bash _ampsweep_gpu_smaug.sh <design> "<levels>" assemble   # once both are done
```

`--batch` never assembles (only the serial default does), hence the explicit `assemble` mode. The generator drives only `source_1` (the first `class: "source"` key that is not `source_2`), so `source_pump` keeps its fixed amplitude; with `--n_probes 1` and the generator's default `n_sources=1` the sweep is a pure amplitude axis.

## `_pumponly_smaug.sh`

```bash
bash _pumponly_smaug.sh <design> [<suffix>]
```

Detached [`_run_pumponly.py`](run_pumponly.md) on a smaug 4090.

| argument / variable | default | meaning |
|---|---|---|
| `$1` DESIGN | required | design path relative to `$HOME/resevoir` |
| `$2` SUFFIX | `pumponly` | `--suffix` |
| `SNAP` (env) | unset | `--snap-interval $SNAP` |
| `PUMPAMP` (env) | unset | `--pump-amp $PUMPAMP` |

Sets the same environment as above, with `SIMPLESIM_SCRATCH_TAG=pumponly_<design basename>`. Log: `$HOME/resevoir/pumponly_<design basename>_<suffix>.log`.

## `_overnight_watch.sh`

A polling watcher for a specific overnight campaign (early August 2026). It prints a line only on completion, stall or failure; silence means the arrays are progressing.

- Counts `part_*` files in seven hard-coded `.npz.parts` directories under `/home/ziga/Lips_project/reservoir_runs` and `/home/ziga/Orion/resevoir/data/lasing_testing` and compares to fixed targets (`05b_harm` 64, `05b_bal` 625, `iso_a50`/`iso_a100` 1000, `05b_meep`/`smaug_a50`/`smaug_a100` 400).
- Every 300 s: `COMPLETE <key> n/t` when a target is reached; `STALLED <key> at n/t for 30min` after 6 polls without a new part; `FAILED <log> gave up on a block` when an `ipc05b_a*.log` under `/home/ziga/Orion/resevoir/` contains `GAVE UP`; `ALL_JOBS_COMPLETE` and exit when all are done.

It is specific to that campaign: the keys, paths and targets are literals. To reuse it, edit the `TGT` table and the `count()` cases.

!!! note
    Per the lab's working rules, long watchers like this one are run in the background, never as a blocking foreground loop.
