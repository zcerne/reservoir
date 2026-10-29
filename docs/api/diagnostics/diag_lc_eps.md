# `diag_lc_eps`

`diagnostics/diag_lc_eps.py` — compares MEEP `get_epsilon_point` with
GPUmeep's material $\varepsilon_{yy}=1/(\varepsilon^{-1})_{yy}$ at identical Ey
Yee points across the **LC reservoir** of ladder config 2: along $y=0$ over the
reservoir x span (means, ratio, max and RMS difference), then on a 25 × 25 grid
over the reservoir ($y\in[-2.5,2.5]$ µm). Clears `GPUMEEP_KOTTKE`,
`GPUMEEP_AREAFRAC`, `MEEP_NO_SUBPIXEL`; enables JAX x64.

!!! warning "Does not run on the current tree"
    Imports `ladder.ladder` (moved to the GPUmeep repository in commit `1bf5189`,
    2026-07-15) and `class_simulation` / `class_simulation_gpu` (removed from
    the repo root in commit `4d17990`, 2026-07-28), with the root hard-coded as
    `/home/cernez/resevoir`. Kept as a record of the July 2026 GPUmeep-vs-MEEP
    parity work; see [Tests and diagnostics](../../tests.md#diagnostics).

!!! note
    It compares the inverse of GPUmeep's $(\varepsilon^{-1})_{yy}$ with MEEP's
    $\varepsilon_{yy}$; for an anisotropic tensor these differ in general.
    [`diag_lc_eps2`](diag_lc_eps2.md) ("CORRECT ε comparison") compares the
    forward $\varepsilon_{yy}$ instead.
