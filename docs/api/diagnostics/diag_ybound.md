# `diag_ybound`

`diagnostics/diag_ybound.py` — checks the LC reservoir's **y boundary**: at the
reservoir's centre x, prints MEEP $\varepsilon_{yy}$ and GPUmeep's pointwise
(sharp) $\varepsilon_{yy}$ from `_eps_sharp_at` at Ey-face y positions within
0.15 µm of $y=\pm r_y/2$ (ladder config 2; $r_y$ = `sizes[1]` or the cell
height).

!!! warning "Does not run on the current tree"
    Imports `ladder.ladder` (moved to the GPUmeep repository in commit `1bf5189`,
    2026-07-15) and `class_simulation` / `class_simulation_gpu` (removed from
    the repo root in commit `4d17990`, 2026-07-28), with the root hard-coded as
    `/home/cernez/resevoir`. Kept as a record of the July 2026 GPUmeep-vs-MEEP
    parity work; see [Tests and diagnostics](../../tests.md#diagnostics).
