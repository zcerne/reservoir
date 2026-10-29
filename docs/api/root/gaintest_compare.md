# `_gaintest_compare.py`

One-off regression check, written on 2026-07-28 after a gain fix: re-run two rows of an **old** amplitude-sweep dataset through the current forward model and compare the outputs.

| constant | value |
|---|---|
| `PATH` | `data/reservoir_clasifications/13_2D_sted_gaintest` (the design to run) |
| `OLD_NPZ` | `data/reservoir_clasifications/13_2D_sted/datasets/amp_sweep.npz` (reference) |
| `ROWS` | `[0, 30]` |

No CLI. Run from the repo root (relative paths). It calls `run._ensure_simplesim()` and [`open_reservoir(PATH, comps)`](../data_gen/gen_common.md#open_reservoir), where `comps` are the old dataset's `components`, so the backend follows the design's `solver` key or `RESERVOIR_SOLVER`.

## Procedure

For each row: `E = old["inputs"][row]`, `new = forward(E)`. If shapes differ and the new size is a multiple of the old (the old set stored one frequency slice of 802 values; the current `forward` concatenates all `n_lam` frequencies of `monitor_2`), the new vector is reshaped to `(n_lam, 802)` and the centre bin `n_lam // 2` is used. It prints max |Ey|, the max relative difference and the RMS ratio $\lVert\text{new}-\text{old}\rVert/\lVert\text{old}\rVert$.

## Output

`_gaintest_row<row>.npz` in the working directory with `old_out`, `new_out`, `E`. Two such files are in the repo root (`_gaintest_row0.npz`, `_gaintest_row30.npz`); [`_meepcheck_compare.py`](meepcheck_compare.md) reads them.

## Gotchas

- `forward(E)` returns `None` on non-master MPI ranks; the script does not guard for that, so run it with one rank (GPUmeep) or expect failures on the other ranks under MPI.
- The "centre bin = signal line" choice assumes `source_1.lam` sits in the middle of `monitor_2.lam_range` (stated in the code comment).
