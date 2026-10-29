# `data_gen/generate_amplitude_sweep_data.py`

Probe set for the **amplitude-dependent best linear approximation** (nonlinearity method C, `n3_amplitude_dependant`): a linear system's fitted operator does not depend on the drive level, so its drift across levels measures nonlinearity.

$M$ random **unit** input directions (shared by all levels) × $L$ drive levels = $L\cdot M$ forward runs. Work item $k = l\cdot M + p$ runs $E = \text{levels}[l]\cdot\text{dirs}[p]$. Amplitudes are real.

## CLI

| flag | type | default | meaning |
|---|---|---|---|
| `--path` | str | required | design folder |
| `--out` | str | `<path>/datasets/amp_sweep.npz` | assembled dataset |
| `--levels` | str | `0.1,0.3,1,3,10` | comma-separated levels |
| `--n_probes` | int | `12` | number of directions $M$ |

plus [extras flags](gen_common.md#add_extras_args) and [common flags](gen_common.md#add_common_args).

!!! note "`--n_sources` defaults to 1 here"
    If `--n_sources` is not given it is set to **1**: the sweep drives one uniform strip across the guide face, whatever the JSON's amplitude-list length. A multi-strip probe would fold input-direction structure into what should be a pure amplitude axis (the first 01/05 sweeps on 2026-08-07 used the JSON's two strips and were discarded). Pass `--n_sources` for a deliberate multi-strip sweep. With one strip each "direction" is ±1, so `--n_probes 1` is the natural choice. A design with `sweep_sources` raises `SystemExit` here, since the default `n_sources=1` cannot be combined with `sweep_sources` (see [`open_reservoir`](gen_common.md#open_reservoir)).

## Procedure

`dirs = default_rng(seed).normal(size=(M, n_strips))`, each row normalised to unit length.

## Output

Parts: `idx`, `output`, `inp`, `level_id`, extras.

| key | shape | meaning |
|---|---|---|
| `inputs` | (L·M, n_strips) float | drive vectors |
| `outputs` | (L·M, F) complex | readout |
| `level_id` | (L·M,) int | index into `levels` |
| `levels` | (L,) float | the levels |
| `out_sensor` | str | sensor key |
| `components` | (n_c,) str | readout components |
| extras | | [as in `_load_extras`](gen_common.md#_load_extras) |

## Example

```bash
python data_gen/generate_amplitude_sweep_data.py --path data/reservoir_clasifications/01_2D_director \
    --levels 0.1,0.3,1,3,10 --n_probes 12
```

On smaug the launcher [`_ampsweep_gpu_smaug.sh`](../root/launchers.md#_ampsweep_gpu_smaugsh) runs this script in batches.

## Recorded runs

- 05d equal-drive ladder (0.3–90, 4 strips co-driven via a separate lips script): `amp_sat ≈ 73` per strip, output compression ~32 % at drive 90 (RC Project history, 2026-09-09→14; figure in [Theory](../../theory/reservoir-computing.md#gain-dye-blocks-and-pump-onoff)).
- 13_2D_sted (pulsed STED dye, levels ≤ 10): normalised gain 1.000 flat to level 3 and 1.003 at 10, i.e. linear; the extension to 30/100/300 gave 1.029 / 1.34 / 5.5 (memory note `project_sted_reservoir_linear_gain_unsaturated`).
