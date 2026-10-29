# `diag_director`

`diagnostics/diag_director.py` — checks that GPUmeep and MEEP see the **same LC
director** in ladder config 2. It loads `class_simulation_gpu` freshly from
file, builds `SimulationGPU(force_fullvector=True)`, sets up its LC
interpolators (`_setup_lc_interp`), and compares them with splines built from
the MEEP-side `class_reservoir.Reservoir.get_results_2d()` (shifted by the
reservoir centre `_meep_center_x`). Prints the `lc_fields.npz` shape and
ranges, both interpolation boxes, and $\langle n_y^2\rangle$ with
$n_y=\sin\theta\sin\varphi$ on a 20 × 20 grid inside the reservoir
($y\in[-2,2]$ µm) for each engine.

!!! warning "Does not run on the current tree"
    Imports `ladder.ladder` (moved to the GPUmeep repository in commit `1bf5189`,
    2026-07-15) and `class_simulation` / `class_simulation_gpu` (removed from
    the repo root in commit `4d17990`, 2026-07-28), with the root hard-coded as
    `/home/cernez/resevoir`. Kept as a record of the July 2026 GPUmeep-vs-MEEP
    parity work; see [Tests and diagnostics](../../tests.md#diagnostics).

```bash
python diagnostics/diag_director.py
```
