# Slurm scripts for Orion

Orion compute nodes have **no GPU**, so both scripts force
`RESERVOIR_SOLVER=meep` and `JAX_PLATFORMS=cpu` even when the design JSON says
`gpumeep`, run MEEP under the `pmp` env's `mpirun`
(`/home/cernez/micromamba/envs/pmp`), and give every array task its own
`SIMPLESIM_SCRATCH_TAG`. Partition `of`, QoS `soft` (partition and QoS are
coupled on Orion: `of` allows `of, soft, quant, meteo, astro`; `xaos` allows only
`xaos` — override both together).

## `slurm_char_array.sh`

One forward run per array task, so the wall time is one MEEP run, not N. Each
task writes its own part; a final `--assemble` combines them. Restored and fixed
2026-07-29 (exports `SIMPLESIM_PATH`/`GPUMEEP_PATH`, forces MEEP/CPU, per-task
scratch tag, `--skip_existing`).

```bash
cd /home/cernez/resevoir
N=$(~/micromamba/envs/pmp/bin/python data_gen/generate_ipc_data.py \
      --path data/lasing_testing/04_LC_4src --n 400 --count)
sbatch --array=0-$((N-1))%40 scripts/slurm_char_array.sh \
      ipc data/lasing_testing/04_LC_4src \
      --n 400 --scale 10 --out_sensor n2f_map --components Ex,Ey,Ez
# when finished (1 rank):
~/micromamba/envs/pmp/bin/python data_gen/generate_ipc_data.py \
      --path data/lasing_testing/04_LC_4src --n 400 --scale 10 \
      --out_sensor n2f_map --components Ex,Ey,Ez --assemble
```

Arguments `<method> <design> [generator args]`, method one of
`superposition | harmonics | ampsweep | ipc | balance` (no `gr` here). One full
node per task: `--nodes=1 --cpus-per-task=72 --mem=180GB --time=2-00:00:00`,
`NRANK=${SLURM_CPUS_PER_TASK:-72}` (the cluster is heterogeneous: taurus 96
cores/2 TB, xaos 72/191 GB, olimp 48, manycore 224; override with
`--cpus-per-task`). Packing several small MPI jobs on one node caused PMI-init
failures and ~26× slowdowns. Log `slurm_char_%A_%a.log` in the submit directory.
Prerequisite: the LC relaxation must already be cached
(`simulation/lc_fields_*.npz`), or every task redoes it.

## `slurm_orion_amp8.sh`

The opposite trade: small 8-rank MPI jobs, many in parallel, for small cells
(e.g. mirror-free 30 × 10 block designs at `run_until=100`) when node
availability, not per-run speed, is the bottleneck.

```bash
N=$(~/micromamba/envs/pmp/bin/python data_gen/generate_amplitude_sweep_data.py \
      --path data/reservoir_types/block_iso_gain \
      --levels 1,2,5,10,20,50,100,200,350,500 --n_probes 12 --count)
sbatch --array=0-$((N-1))%12 scripts/slurm_orion_amp8.sh \
      ampsweep data/reservoir_types/block_iso_gain \
      --levels 1,2,5,10,20,50,100,200,350,500 --n_probes 12 \
      --out_sensor n2f_map --components Ex,Ey,Ez
# afterwards: same generator call with --assemble
```

Method table as `slurm_lips_array.sh` (includes `gr`). `--ntasks=8
--cpus-per-task=1 --mem=32GB --time=1-00:00:00`, log
`/home/cernez/resevoir/slurm_amp8_%A_%a.log`. The header warns that co-located
MEEP jobs have caused PMI-init failures and large slowdowns; fall back to
`slurm_char_array.sh` or add `--exclusive` if that happens.
