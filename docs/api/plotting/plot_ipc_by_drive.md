# `plotting/plot_ipc_by_drive.py`

The standard single-panel Dambre IPC figure ([`plot_n6_dambre_ipc`](plot_function_n6_dambre_ipc.md)) for each drive amplitude of a 4-source IPC set, for the field and the intensity readout. No cross-drive comparison (that is [`plot_ipc_drive_comparison`](plot_ipc_drive_comparison.md)).

This is `plot_main.py`'s n6 step on its own: `plot_main` has no n6-only option and would run n1–n7 for the whole suffix.

The module also provides `_reduce_state`, which [`ipc_degree_field_vs_intensity`](ipc_degree_field_vs_intensity.md), [`plot_ipc_summed_intensity`](plot_ipc_summed_intensity.md) and [`plot_encoding_parity`](plot_encoding_parity.md) import.

## Command line

```text
python plotting/plot_ipc_by_drive.py [--path PATH] [--fig-dir FIG_DIR]
       [--stem STEM] [--drives DRIVES [DRIVES ...]] [--max-degree MAX_DEGREE]
```

| flag | default | meaning |
|---|---|---|
| `--path` | `<repo>/data/reservoir_types/res_iso_gain/05` | reservoir directory holding `datasets/` and `figures/` |
| `--fig-dir` | `<path>/figures` | output directory |
| `--stem` | `ipc_4src_a` | dataset stem; the drive is appended |
| `--drives` | `50 100` | drive amplitudes (integers) |
| `--max-degree` | `5` | highest total polynomial degree of the IPC targets |

**Inputs:** `<path>/datasets/<stem><drive>.npz` with `inputs` and `outputs`. Missing drives print `MISSING … — skipping`.
**Outputs:** `<fig-dir>/n6_dambre_ipc<tag><drive>_n6_field.png` and `…_n6_intensity.png`, where `tag` is the stem without a leading `ipc` (default `_4src_a`), e.g. `n6_dambre_ipc_4src_a50_n6_field.png`.

```bash
python plotting/plot_ipc_by_drive.py
python plotting/plot_ipc_by_drive.py --path data/reservoir_types/res_lc_gain/05b
python plotting/plot_ipc_by_drive.py --drives 50 100 --max-degree 5
```

`--max-degree` defaults to 5, the setting used for the existing `ipc_50_vs_100.png` (05 field a50 total = 25.60, per the module docstring). `Validator.dambre` uses `max_degree=3`; pass `--max-degree 3` to reproduce the n6 figures of `plot_main`.

## Functions

### `main`

```python
main() -> None
```

Parses the command line; for each drive it loads the dataset, forms the field (`outputs`) and intensity (`|outputs|²`) states, reduces each with `_reduce_state`, runs [`n6.dambre_ipc`](../characterization/n6_dambre.md#dambre_ipc)`({"inputs": U, "outputs": Xr}, max_degree=…, max_features=Xr.shape[1])` and plots it. Prints the total and the nonlinear fraction.

## Internal helpers

| helper | what it does |
|---|---|
| `_reduce_state(X)` | copy of `Validator._reduce_state` on a bare array: flatten to `(M, F)`; `k = min(F, max(4, M // 10))`; if `F <= k` return the flattened array; else centre, SVD, cut `k` to `max(4, numerical rank)` (singular values above `1e-8 · s_1`) and return the `(M, k)` PCA scores `Xc @ Vt[:k].conj().T`. Prints the reduction |

Passing `max_features=Xr.shape[1]` opts out of `dambre_ipc`'s own evenly spaced channel cap, which would cut PCA scores out of variance order.

## Gotchas

- `_reduce_state` is a copy, not an import. If `Validator._reduce_state` changes, this one (and the third copy in `plot_ipc_drive_comparison`) must be updated by hand.
- Field and intensity see complementary halves of the target family: \|E\|² is even in the drive and has exactly zero capacity at odd degrees; the field is odd and reaches even degrees only through a weak even component.
