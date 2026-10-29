# `data_gen/generate_balance_scale_data.py`

Runs the UCI **Balance Scale** dataset through the optical reservoir: the task training set. The four attributes (left weight, left distance, right weight, right distance) map onto the four source strips, one feature per strip. The label (L, B, R) compares the products $LW\cdot LD$ and $RW\cdot RD$: a degree-2 function of the inputs that no linear readout of the raw features can express. Per the docstring, `scripts/train_balance_scale_nn.py` gives the reference numbers (linear ~0.89, sigmoid ~0.96 test accuracy).

Drive level matters. The docstring cites design 04's amplitude sweep: response 11 % compressed at amplitude 10 and about halved by 35. Features are therefore mapped into `[--amp_min, --amp_max] = [10, 50]` so the reservoir sits in the saturating regime.

The whole sensor array is saved for every component by default, so the readout (region, polarisation, field or intensity) is chosen at analysis time.

## CLI

| flag | type | default | meaning |
|---|---|---|---|
| `--path` | str | required | design folder; must have 4 input channels |
| `--out` | str | `<path>/datasets/balance_scale.npz` | assembled dataset |
| `--amp_min` | float | `10.0` | amplitude of a feature's minimum |
| `--amp_max` | float | `50.0` | amplitude of a feature's maximum |
| `--full_sensor` | flag | on | store the whole near2far map per component |
| `--last_column_only` | flag | — | sets `full_sensor` off: only the far screen's last column |

plus [extras flags](gen_common.md#add_extras_args) and [common flags](gen_common.md#add_common_args). `--full_sensor` only has an effect with a near2far `--out_sensor`.

## Functions

### `load_balance_scale`

```python
load_balance_scale(repo_root) -> (X, y)
```

Reads `<repo_root>/data/balance_scale/balance-scale.data`; if absent, downloads it from the UCI URL (`UCI` constant) with a browser User-Agent and caches it there. Returns `X` (625, 4) float64 and `y` (625,) int64 with `CLASSES = ["L", "B", "R"]` → 0, 1, 2.

### `main`

Per-feature min–max → `[amp_min, amp_max]`: `A = amp_min + (X - lo)/(hi - lo)·(amp_max - amp_min)`. Exits if the design's `n_strips ≠ 4`. Item `k` runs `forward(A[k].astype(complex))` (real values; the complex cast has zero imaginary part).

## Output

Parts: `idx`, `output`, `inp` (raw features), `amp`, `label`, extras.

| key | shape | meaning |
|---|---|---|
| `inputs` | (625, 4) | raw UCI features |
| `amplitudes` | (625, 4) | drive amplitudes |
| `labels` | (625,) int | 0 = L, 1 = B, 2 = R |
| `outputs` | (625, F) complex | readout |
| `components` | (n_c,) str | |
| `class_names` | (3,) str | `L`, `B`, `R` |
| `sensor_shape` | int array | `[n_c, side, side]` if `full_sensor` and the per-component length is a perfect square, else `[n_c, n_per]` |
| `amp_range` | (2,) | `[amp_min, amp_max]` |
| extras | | [`_load_extras`](gen_common.md#_load_extras) |

Example of a stored file: `data/lasing_testing/05b_LC_patches/datasets/balance_scale_a10_50.npz` has `outputs` (625, 1200), `sensor_shape` `[3, 20, 20]` (a 20 × 20 near2far map per component), `m2_Ex/Ey/Ez` (625, 61, 402).

## Example

```bash
N=$(python data_gen/generate_balance_scale_data.py --path data/lasing_testing/04_LC_4src --count)
python data_gen/generate_balance_scale_data.py --path data/lasing_testing/04_LC_4src \
    --out_sensor n2f_map --components Ex,Ey,Ez --batch 0 --batch_size 50 --skip_existing
python data_gen/generate_balance_scale_data.py --path data/lasing_testing/04_LC_4src \
    --out_sensor n2f_map --components Ex,Ey,Ez --assemble
```

Size: a 200 × 200 far-field map over three components is ~1.9 MB per sample, ~1.2 GB for the 625-sample set (docstring).

## Gotchas

- The square test for `sensor_shape` does not know how many wavelengths were selected with `--n2f_lam`; with more than one wavelength the per-component length is `n_lam·nx·ny` and the reshape hint can be wrong.
- `n_sources` is passed through; on a 2-strip design `--n_sources 4` gives the required four channels in memory.
