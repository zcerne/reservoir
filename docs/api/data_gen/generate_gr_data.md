# `data_gen/generate_gr_data.py`

Probe set for the **generalisation rank** (Legenstein & Maass 2007, §5), the companion of the IPC/kernel set. The kernel rank (from [`generate_ipc_data.py`](generate_ipc_data.md)) counts how many independent states $M$ distinct inputs produce. The generalisation rank counts how far the state moves when **one** input is repeated with noise. Legenstein & Maass bound the readout's VC dimension by the rank of the state matrix over noisy variations of one signal (rank ≤ VC-dim ≤ rank + 1) and predict performance by kernel rank − generalisation rank.

Defaults reproduce their protocol: 4 templates × 125 jittered versions = 500 probes.

Noise must enter **before** the medium: adding noise to recorded fields measures the noise, not the reservoir (tried 2026-08-04). FDTD is deterministic, so the only noise is the drive jitter `--sigma`, physically laser amplitude noise.

## CLI

| flag | type | default | meaning |
|---|---|---|---|
| `--path` | str | required | design folder |
| `--out` | str | `<path>/datasets/gr.npz` | assembled dataset |
| `--n_base` | int | `4` | number of base inputs |
| `--n_rep` | int | `125` | replicas per base; replica 0 is the clean base |
| `--sigma` | float | `0.02` | std of the per-strip jitter in units of $u$ (0.02 = 2 % of the full range) |
| `--readout` | `field` \| `intensity` | `field` | applied at assemble only |
| `--scale` | float | `1.0` | physical amplitude = scale·u; keep equal to the IPC set's `--scale`, or KR and GR are measured at different drives |

plus [extras flags](gen_common.md#add_extras_args) and [common flags](gen_common.md#add_common_args).

## Procedure

`base = rng.uniform(-1, 1, (n_base, n_strips))`, `jit = rng.normal(0, sigma, (n_base, n_rep, n_strips))` with `jit[:, 0] = 0`, `U = clip(base + jit, -1, 1)` flattened to `(n_base·n_rep, n_strips)`. Item `m` runs `forward((scale·U[m]).astype(complex))`.

## Output

| key | shape | meaning |
|---|---|---|
| `inputs` | (N, n_strips) | $u$ |
| `outputs` | (N, F) | field, or $\lvert E\rvert^2$ with `--readout intensity` |
| `base_id`, `rep_id` | (N,) int | base and replica index |
| `sigma`, `n_base`, `n_rep`, `scale` | scalar | as passed |
| `readout`, `components`, `out_sensor` | | readout description |
| extras | | [`_load_extras`](gen_common.md#_load_extras) |

## Example (from the docstring)

```bash
N=$(python data_gen/generate_gr_data.py --path <design> --n_base 4 --n_rep 125 --count)
sbatch --array=0-$((N-1))%8 --export=ALL,BATCH_SIZE=50 scripts/slurm_lips_array.sh \
    gr <design_on_project> --n_base 4 --n_rep 125 --sigma 0.02 --scale 50 \
    --out_sensor n2f_map --components Ex,Ey,Ez
python data_gen/generate_gr_data.py --path <design> --n_base 4 --n_rep 125 --assemble
```

!!! warning
    `open_reservoir` is called without `drop_sensors`/`keep_sensors`, so the default drop list always applies and `--drop_sensors` / `--keep_sensors` are parsed but ignored by this generator.
