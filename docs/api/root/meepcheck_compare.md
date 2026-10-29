# `_meepcheck_compare.py`

Companion of [`_gaintest_compare.py`](gaintest_compare.md): runs the same two rows through the forward model again (intended with the MEEP backend) and compares to the GPUmeep outputs saved by `_gaintest_compare.py`.

| constant | value |
|---|---|
| `PATH` | `data/reservoir_clasifications/13_2D_sted_gaintest` |
| `OLD_NPZ` | `data/reservoir_clasifications/13_2D_sted/datasets/amp_sweep.npz` (used only for `inputs` and `components`) |
| `ROWS` | `[0, 30]` |

No CLI. The backend is whatever [`open_reservoir`](../data_gen/gen_common.md#open_reservoir) resolves; to make this a MEEP check, set `RESERVOIR_SOLVER=meep` (inference from the file name; the script does not set it). MPI-safe: non-master ranks skip the comparison.

## Procedure

For each row: `meep = forward(E)`; load `new_out` from `_gaintest_row<row>.npz` as the GPUmeep reference; reshape the MEEP vector to `(n_lam, size_gpu)` and take the centre bin; print max |Ey| of both, max relative difference and RMS ratio.

## Output

`_meepcheck_row<row>.npz` with `meep_out`, `gpu_out`, `E`. `_meepcheck_row0.npz` is in the repo root.

Context: the GPUmeep/MEEP comparison of single-pass saturable gain was closed on 2026-08-04 with no GPUmeep bug; the remaining residual was traced to MEEP's own chunk-boundary dependence (RC Project history, 2026-08-04).
