# `train_balance_scale_readout`

`scripts/train_balance_scale_readout.py` — trains a linear (softmax-ridge)
readout on the reservoir's far-field sensor for the Balance Scale task set
written by [`generate_balance_scale_data.py`](../data_gen/generate_balance_scale_data.md).
Instead of all pixels it uses **N randomly placed sensor points** — physically N
photodetectors — because 120 000 features against 625 samples fit any labelling;
sweeping N also answers how many detectors the device needs.

Readout modes: `intensity` ($|E|^2$ per point, what a photodetector measures,
default), `field` (Re and Im separately, coherent detection, an upper bound),
`both`.

Numbers to beat (from [`train_balance_scale_nn.py`](train_balance_scale_nn.md)
on the same protocol): logistic on the raw 4 features ~0.89, sigmoid MLP ~0.96.

## Command line

```bash
python scripts/train_balance_scale_readout.py --path data/lasing_testing/04_LC_4src
python scripts/train_balance_scale_readout.py --path ... --n_points 10,25,50,100,200 --repeats 5
```

| flag | type | default | meaning |
|---|---|---|---|
| `--path` | str | required | design folder |
| `--dataset` | str | `balance_scale.npz` | file in `<path>/datasets/` |
| `--n_points` | str | `"10,25,50,100,200"` | detector counts |
| `--mode` | `intensity`/`field`/`both` | `intensity` | features per point |
| `--repeats` | int | `5` | random detector layouts per N |
| `--test_frac` | float | `0.3` | test fraction (one fixed split for all N and repeats) |
| `--ridge` | float | `1e-3` | L2 weight |
| `--seed` | int | `0` | split seed |
| `--components` | str | `None` | restrict to these polarizations, e.g. `Ex,Ey` (default all) |

**Inputs:** `outputs` `(n, n_comp·n_pix)` complex, `labels`, `components`.
**Outputs:** printed accuracy per N and
`<path>/datasets/<stem>_readout_<mode><tag>.json` (`tag` = `_ExEy` style when
`--components` is a strict subset) with `mode`, `components`, `ridge`,
`repeats`, `test_frac` and `rows` (`n_points`, `n_features`, `test_acc_mean`,
`test_acc_std`).

## Functions

### `softmax_ridge`

```python
softmax_ridge(Xtr, ytr, Xte, yte, n_out=3, epochs=3000, lr=0.5, ridge=1e-3) -> (train_acc, test_acc)
```

Multinomial logistic regression with L2, full batch; features standardized
with **train** statistics only (std below 1e-12 replaced by 1). Also used by
[`random_sigmoid_reference`](../characterization/random_sigmoid_reference.md).

### `features`

```python
features(out, shape, comps, pts, mode, keep=None) -> ndarray
```

Reshapes `out` to `(n, n_comp, n_pix)`, keeps the components in `keep`, picks
pixels `pts` and returns intensity, `[Re, Im]` or both, flattened per sample.
`shape` is unused. The docstring explains why `keep` matters: on the pumped
cavity the far field is 42 % Ez, which the Ey signal cannot excite in 2D — it is
the pump re-radiated by the dye — and reading it is worth ~0.04 of accuracy by
itself.

### `main`

CLI entry point. Detector layouts use seeds `1000 + r`, so the same N gives the
same layouts across modes.

## Recorded results

`data/lasing_testing/05_cav_4src/datasets/balance_scale_readout_*_ExEy.json`
(Ex+Ey, ridge 1e-3), test accuracy by N = 10 / 25 / 50 / 100 / 200:

| mode | accuracy |
|---|---|
| field | 0.895 / 0.935 / 0.941 / 0.933 / 0.955 |
| intensity | 0.852 / 0.896 / 0.908 / 0.909 / 0.903 |

[`random_sigmoid_reference`](../characterization/random_sigmoid_reference.md)
quotes "LC peak 0.937, iso peak 0.927".
