# `data_gen/generate_ipc_data.py`

Probe set for the **Dambre information processing capacity** (nonlinearity method F, the reference method). It also feeds the linear residual (n2), Volterra (n5) and the MODES analyses, and the XOR readout ([`train_xor_ipc.py`](../root/train_xor_ipc.md)).

Inputs are i.i.d. $u \sim U[-1, 1]$ per channel, as the Legendre basis requires. $M$ real input vectors, one forward run each. Use $M \gg$ the number of output features.

Parts always store the raw complex field. `--readout intensity` applies $|E|^2$ at assemble time only, so switching readouts never needs a regeneration.

## CLI

Script flags:

| flag | type | default | meaning |
|---|---|---|---|
| `--path` | str | required | design folder |
| `--out` | str | `<path>/datasets/ipc.npz` | assembled dataset |
| `--n` | int | `400` | number of probes $M$ |
| `--readout` | `field` \| `intensity` | `field` | applied at assemble only |
| `--offset` | float | `0.0` | constant drive bias: amplitude = offset + scale·drive (amplitude encoding only) |
| `--scale` | float | `1.0` | physical amplitude scale |
| `--encode` | `amplitude` \| `intensity` \| `phase` | `amplitude` | what $u$ drives (below) |

plus [`--extras/--no_extras/--n2f_lam`](gen_common.md#add_extras_args) (extras on by default) and [the common flags](gen_common.md#add_common_args).

Encodings (the stored `inputs` are always $u$):

| `--encode` | physical amplitude per channel | note |
|---|---|---|
| `amplitude` | $\text{offset} + \text{scale}\cdot u$ | signed drive; negative values are a π phase flip |
| `intensity` | $\text{scale}\sqrt{(u+1)/2}$ | non-negative; $u$ sets the intensity, so an intensity readout spans all polynomial degrees in $u$ |
| `phase` | $\text{scale}\,e^{i\pi u/2}$ | constant magnitude, phase in $[-\pi/2, \pi/2]$; **MEEP backend only** ([`forward`](gen_common.md#forwarde) refuses complex drives on GPUmeep) |

`--offset` with a non-amplitude encoding exits with `--offset is defined for amplitude encoding only`. `offset > scale` keeps the drive positive (parks the operating point at the medium's knee and breaks the $u\to-u$ parity).

## Procedure

`U = default_rng(seed).uniform(-1, 1, (n, n_strips))`; item `m` runs `forward((offset + scale·drive(U[m])).astype(complex))` and saves `output`, `inp = U[m]` and the extras. The probe table depends only on `--seed`, so every array task rebuilds the same table.

## Output

Parts: `<out>.parts/part_{m:06d}.npz` with `idx`, `output`, `inp`, extras.

Assembled `<out>`:

| key | shape | meaning |
|---|---|---|
| `inputs` | (M, n_strips) float | $u$ |
| `outputs` | (M, F) complex (or float with `--readout intensity`) | readout vector (layout in [`forward`](gen_common.md#forwarde)) |
| `scale`, `offset` | scalar | drive scale and bias |
| `readout`, `encode` | str | as passed |
| `components` | (n_c,) str | readout components |
| `out_sensor` | str | sensor key, `monitor_2` if none given |
| `m2_*`, `eq_*`, `pop_*`, `ls_*` | (M, ...) or shared | [extras](gen_common.md#_load_extras) |

## Examples

```bash
# serial (one process)
python data_gen/generate_ipc_data.py --path data/reservoir_clasifications/01_2D_director --n 400

# array: count, run one block per task, assemble
N=$(python data_gen/generate_ipc_data.py --path <design> --n 1000 --count)
python data_gen/generate_ipc_data.py --path <design> --n 1000 --scale 70 \
    --components Ey --batch 0 --batch_size 50 --skip_existing
python data_gen/generate_ipc_data.py --path <design> --n 1000 --scale 70 --components Ey --assemble
```

The docstring's array example uses `slurm_char_array.sh`; the lips equivalents are in `scripts/` (see [Running](../../user-guide/running.md)).

## Recorded runs

- 05d, 1000 probes, `--scale 70` (signed ±70): standardised Ey@1064 Dambre capacity |E| 15.7, Re/Im 30.3 of 125 targets (degree ≤ 5). Span encoding `--offset 70 --scale 40` (30–110): |E| 25.9, Re/Im 26.5. Phase encoding at 110: 8–14 (RC Project history, 2026-09-09→14).
- lips cost on 05b (F5 CPU, 128 ranks): ~4 min per sample, of which one FDTD is ~37 s; the rest is LC load and geometry setup (RC Project history, 2026-08-04).
- A 1000-probe set with all three components and extras is ~1–1.5 GB on disk (e.g. `06_recurrent_R01/datasets/ipc_signed70.npz`, 1.48 GB).

## Gotchas

- `run_one` checks `--skip_existing` itself as well as through `run_mode` (left over from before `run_mode` handled it); harmless.
- The intensity readout makes every odd capacity exactly zero under amplitude encoding (the readout is even in the amplitude). This is the parity rule in [Theory](../../theory/reservoir-computing.md#why-only-odd-nonlinearity).
