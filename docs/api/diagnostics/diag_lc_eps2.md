# `diag_lc_eps2`

`diagnostics/diag_lc_eps2.py` — the corrected LC comparison: GPUmeep's
**forward** 3 × 3 tensor at the Ey face from `_kottke_eps_at(0.0, 0.5)`
(components `exx, eyy, ezz, exy, exz, eyz`) vs MEEP $\varepsilon_{yy}$ on a
25 × 25 grid over the reservoir of ladder config 2. Prints means, ratio, RMS and
max difference, and $\langle\varepsilon_{xy}\rangle$ of GPUmeep with a flag for
off-diagonal content (> 0.01). MEEP's $\varepsilon_{xy}$ is not queried (stored
as 0).

!!! warning "Does not run on the current tree"
    Imports `ladder.ladder` (moved to the GPUmeep repository in commit `1bf5189`,
    2026-07-15) and `class_simulation` / `class_simulation_gpu` (removed from
    the repo root in commit `4d17990`, 2026-07-28), with the root hard-coded as
    `/home/cernez/resevoir`. Kept as a record of the July 2026 GPUmeep-vs-MEEP
    parity work; see [Tests and diagnostics](../../tests.md#diagnostics).
