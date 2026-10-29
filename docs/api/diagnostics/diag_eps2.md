# `diag_eps2`

`diagnostics/diag_eps2.py` — the corrected version of [`diag_eps`](diag_eps.md):
samples MEEP $\varepsilon_{yy}$ at **exactly** GPUmeep's Ey Yee points
($x_i=i\,dx-c_x/2$, $y=(j_m+\tfrac12)dx-c_y/2$, $j_m=N_y/2$) in config 4 and
compares over the first mirror (±0.05 µm margin): means, their ratio, max and
RMS difference. Saves `/home/cernez/resevoir/diag_eps2.npz` (`xg`, `eps_m`,
`eps_g`, `mx0`, `mx1`).

!!! warning "Does not run on the current tree"
    Imports `ladder.ladder` (moved to the GPUmeep repository in commit `1bf5189`,
    2026-07-15) and `class_simulation` / `class_simulation_gpu` (removed from
    the repo root in commit `4d17990`, 2026-07-28), with the root hard-coded as
    `/home/cernez/resevoir`. Kept as a record of the July 2026 GPUmeep-vs-MEEP
    parity work; see [Tests and diagnostics](../../tests.md#diagnostics).

```bash
python diagnostics/diag_eps2.py
```

## Recorded result

From the committed `diagnostics/diag_eps2.npz`: MEEP $\langle\varepsilon_{yy}\rangle=2.877$,
GPUmeep 3.093 (ratio 1.075), max $|\Delta\varepsilon|=1.26$, RMS 0.43 over the
mirror-1 window: at the time, GPUmeep's mirror was optically denser than
MEEP's at the same Yee points. The cause is not recorded here;
[`diag_mirror_cells`](diag_mirror_cells.md) compares the layer edges cell by cell.
