# `debug_eps3`

`diagnostics/debug_eps3.py` — A/B test of MEEP subpixel averaging on ladder
config 2 with the existing cached LC field: runs the MEEP `Simulation` twice,
with `MEEP_NO_SUBPIXEL` unset ("ON (default)") and set to `"1"` ("OFF"), and
prints the maximum $|E_y|$ at `monitor_2` for each.

!!! warning "Does not run on the current tree"
    Imports `ladder.ladder` (moved to the GPUmeep repository in commit `1bf5189`,
    2026-07-15) and `class_simulation` / `class_simulation_gpu` (removed from
    the repo root in commit `4d17990`, 2026-07-28), with the root hard-coded as
    `/home/cernez/resevoir`. Kept as a record of the July 2026 GPUmeep-vs-MEEP
    parity work; see [Tests and diagnostics](../../tests.md#diagnostics).

```bash
python diagnostics/debug_eps3.py
```
