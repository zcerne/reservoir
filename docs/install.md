# Installation

Reservoir is a set of scripts, run from the repo root. Nothing needs to be installed, but the repo needs its three sibling libraries and a Python environment that has all of their dependencies.

## Dependencies

| package | needed for |
|---|---|
| numpy, scipy, matplotlib | everything |
| jax (CUDA 12) | LC relaxation (LCrelax) and the GPUmeep backend |
| pymeep (MPI build) | the MEEP backend |
| torch, scikit-learn | `class_neural_network.py`, `fun_training.py` (MNIST, Iris, the dense readouts) |
| nlopt | legacy scripts only |

!!! warning
    On 2026-10-28 neither workbox environment (`mp`, `pmp`) has torch or scikit-learn. Install them into the environment you train in, or train on a machine whose environment has them.

## Sibling libraries

| library | how it is found |
|---|---|
| SimpleSim | `$SIMPLESIM_PATH`, else a sibling `SimpleSim/gitcode` found by walking up from this repo, else `~/Nextcloud/Doktorski/Projects/SimpleSim/gitcode` |
| GPUmeep | `$GPUMEEP_PATH=<GPUmeep>/src` (SimpleSim's `locate.py` also searches sibling checkouts) |
| LCrelax | through SimpleSim. If you also put BlockOptimization on `PYTHONPATH`, list LCrelax **first**. |

On lips the IPC scripts look for SimpleSim and GPUmeep under `/project/cerneziga/code/` before `/home` (commit `32f275d`).

## Environment variables

| variable | effect |
|---|---|
| `RESERVOIR_SOLVER` | `meep` or `gpumeep`: the backend used by the dataset generators |
| `SIMPLESIM_SCRATCH_TAG` | a unique tag per concurrent process, so parallel runs do not overwrite each other's scratch files |
| `XLA_PYTHON_CLIENT_PREALLOCATE=false` | required when several JAX processes share one GPU |
| `JAX_COMPILATION_CACHE_DIR` | persistent compile cache; `data_gen/_gen_common.py` defaults it to `~/.cache/jax_compile` |
| `GPUMEEP_PRECISION` | `fp64` (default) or `fp32` for the GPUmeep backend |

!!! note "`run.py` and the JSON `solver` key"
    Without `--backend`, `run.py` runs the engine the design's `"solver"` names (`RESERVOIR_SOLVER` overrides it), the same rule as the dataset generators, and prints which one it runs. Before commit `bfd2d81` it ran MEEP whatever the JSON said.

## Machines

| machine | environment | use for |
|---|---|---|
| workbox | `~/micromamba/envs/pmp` (MEEP + JAX) | small runs, analysis, plotting |
| smaug (4× RTX 4090) | `/home/cernez/micromamba/envs/pmp` | GPUmeep dataset generation; launchers `*_smaug.sh` |
| lips F5-gpu (GH200) | `/project/cerneziga/micromamba/envs/opt` (aarch64) | large GPUmeep datasets (IPC) |
| lips F5 (x86 CPU) | `/project/cerneziga/mamba_x86/envs/pmp` | MEEP datasets with MPI ranks |

The Slurm and shell launchers are documented in [API → scripts → Slurm (lips)](api/scripts/slurm-lips.md), [Slurm (Orion)](api/scripts/slurm-orion.md), [Shell (smaug and workbox)](api/scripts/shell-smaug-workbox.md) and [root launchers](api/root/launchers.md). Submit Slurm jobs on lips only, to F5 / F5-gpu.

## Running

See [User guide → Running](user-guide/running.md) for every stage with exact commands.

## Building this documentation

```bash
cd Reservoir/gitcode
uvx --with mkdocs-material==9.5.39 --from mkdocs==1.6.1 mkdocs serve     # live preview on :8000
uvx --with mkdocs-material==9.5.39 --from mkdocs==1.6.1 mkdocs build     # static site in site/ (git-ignored)
```
