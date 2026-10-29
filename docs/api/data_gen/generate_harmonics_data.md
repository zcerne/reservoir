# `data_gen/generate_harmonics_data.py`

Probe set for **harmonic and intermodulation distortion** (nonlinearity method D, `n4_harmonics_distortion.harmonic_specter`). One or two integer "tones" are assigned to input channels and swept over one period of a phase parameter $t$; one forward run per $t$. A DFT over the sweep index then shows the fundamentals, harmonics and intermodulation products.

Use well-separated integer tones (default 3, 5) on distinct channels, and $N_t > 2\cdot\text{max\_order}\cdot\text{max\_tone}$.

## CLI

| flag | type | default | meaning |
|---|---|---|---|
| `--path` | str | required | design folder |
| `--out` | str | `<path>/datasets/harmonics.npz` | assembled dataset |
| `--tones` | str | `3,5` | integer tones |
| `--amps` | str | `None` | one amplitude per tone; default 1.0 each. Count mismatch → `SystemExit` |
| `--channels` | str | `None` | strip index per tone; default `0, 1, ...`. Must be one valid index (`< n_strips`) per tone |
| `--n_t` | int | `64` | samples per period |

plus [extras flags](gen_common.md#add_extras_args) and [common flags](gen_common.md#add_common_args).

## Procedure

`t_j = 2π j / n_t`. Item `j` builds

$$E = \sum_k a_k\, e^{i\,m_k t_j}\,\hat e_{c_k}$$

(complex), saves `output = forward(E)`, `inp = E`, `t = t_j`.

!!! note "Real-cosine drive restored in `eb42228`"
    `forward` gets `E.real`, the real-cosine drive $\cos(m_k t)$ the analysis expects; `inputs` stays complex. Between the phase-encoding change of 2026-09-10 (`116486b`) and `eb42228` the complex `E` was passed on: GPUmeep raised `ValueError` for every $t_j \neq 0$, and MEEP ran it as a **phase-encoded** CW drive, so MEEP harmonics sets made in that window are not real-cosine sweeps. Older datasets (e.g. `01_2D_director/datasets/harmonics.npz`) predate the change.

## Output

| key | shape | meaning |
|---|---|---|
| `outputs` | (n_t, F) complex | readout |
| `inputs` | (n_t, n_strips) complex | the complex drive vectors |
| `t` | (n_t,) | phase parameter |
| `tones`, `amps` | (n_tones,) | as passed |
| `components`, `out_sensor` | | readout description |
| extras | | [`_load_extras`](gen_common.md#_load_extras) |

## Example

```bash
python data_gen/generate_harmonics_data.py --path data/reservoir_clasifications/01_2D_director \
    --tones 3,5 --channels 0,1 --n_t 64
```

## Recorded result

Design 04 (LC + dye gain), tones 3 and 5 on two strips, amplitude 10, $N_t = 64$, complex Ey of the near2far last column: order-1 power 5.86e3, order 3 9.51 (0.16 % of the fundamental), order 5 2.8e-2, **all even orders 0**; THD 3.57e-2, IMD 3.52e-4 (RC How good is reservoir, §4b, 2026-07-28). The same run read as intensity showed only even orders, which is the readout's own nonlinearity.
