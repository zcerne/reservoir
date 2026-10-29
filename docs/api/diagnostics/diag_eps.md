# `diag_eps`

`diagnostics/diag_eps.py` — compares MEEP `get_epsilon_point` with GPUmeep's
per-cell permittivity along the Bragg-mirror (DBR) axis of ladder config 4 at
$y=0$. MEEP is sampled 4× finer than the grid ($\varepsilon_{yy}$ and
$\varepsilon_{xx}$); GPUmeep's $\varepsilon=1/(\varepsilon^{-1})$ from
`material.iyy_Ey`, `ixx_Ex` at the Ey-face x positions. Prints the ranges, the
mean $\varepsilon_{yy}$ and mean $1/\varepsilon_{yy}$ over the mirror span
(the harmonic mean sets the reflectivity), and saves
`/home/cernez/resevoir/diag_eps.npz` (`xs`, `m_yy`, `m_xx`, `xg`, `g_yy`, `g_xx`, `mx0`, `mx1`).
Clears `GPUMEEP_KOTTKE` and `MEEP_NO_SUBPIXEL` first.

!!! warning "Does not run on the current tree"
    Imports `ladder.ladder` (moved to the GPUmeep repository in commit `1bf5189`,
    2026-07-15) and `class_simulation` / `class_simulation_gpu` (removed from
    the repo root in commit `4d17990`, 2026-07-28), with the root hard-coded as
    `/home/cernez/resevoir`. Kept as a record of the July 2026 GPUmeep-vs-MEEP
    parity work; see [Tests and diagnostics](../../tests.md#diagnostics).

```bash
python diagnostics/diag_eps.py
```

## Recorded result

The committed `diagnostics/diag_eps.npz` (read with numpy for this page):
mirror span $x\in[-5.356,-4.750]$ µm; MEEP $\langle\varepsilon_{yy}\rangle=3.244$,
GPUmeep 3.427; $\langle1/\varepsilon_{yy}\rangle$ 0.3553 vs 0.3508; both
ranges 1.0–5.74 (MEEP) and 1.0–5.76 (GPUmeep).
