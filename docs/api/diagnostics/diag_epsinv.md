# `diag_epsinv`

`diagnostics/diag_epsinv.py` — prints MEEP $\varepsilon_{yy}$ next to GPUmeep's
$1/(\varepsilon^{-1})_{yy}$ at Ey-face points across the LC reservoir of ladder
config 2 (every 5th cell), then MEEP `get_epsilon_inv_point` vs GPUmeep
$(\varepsilon^{-1})_{yy}$ at the last point.

!!! warning "Does not run on the current tree"
    Imports `ladder.ladder` (moved to the GPUmeep repository in commit `1bf5189`,
    2026-07-15) and `class_simulation` / `class_simulation_gpu` (removed from
    the repo root in commit `4d17990`, 2026-07-28), with the root hard-coded as
    `/home/cernez/resevoir`. Kept as a record of the July 2026 GPUmeep-vs-MEEP
    parity work; see [Tests and diagnostics](../../tests.md#diagnostics).

!!! warning "Also broken on its own"
    `range(int(rx0+cx/2)/1, int(rx1+cx/2)/1, 5)` passes floats to `range`
    (`TypeError` in Python 3), and the bounds are positions in µm, not cell
    indices (a division by `dx` is missing).

```bash
python diagnostics/diag_epsinv.py
```
