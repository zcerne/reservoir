# `diag_mirror_cells`

`diagnostics/diag_mirror_cells.py` — cell-by-cell table of GPUmeep's
analytic-Kottke mirror $\varepsilon_{yy}$ (overlay of the isotropic mirror
layers on vacuum, `_overlay_iso_full(base, 0.0, 0.5)`) against MEEP
`get_epsilon_point` (subpixel ON) across the first ~0.75 µm of the DBR in
ladder config 4. Also lists the first 6 layers with their thickness in cells.
Clears `GPUMEEP_SHARP` and `MEEP_NO_SUBPIXEL`.

!!! warning "Does not run on the current tree"
    Imports `ladder.ladder` (moved to the GPUmeep repository in commit `1bf5189`,
    2026-07-15) and `class_simulation` / `class_simulation_gpu` (removed from
    the repo root in commit `4d17990`, 2026-07-28), with the root hard-coded as
    `/home/cernez/resevoir`. Kept as a record of the July 2026 GPUmeep-vs-MEEP
    parity work; see [Tests and diagnostics](../../tests.md#diagnostics).
