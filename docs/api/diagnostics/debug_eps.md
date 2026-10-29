# `debug_eps`

`diagnostics/debug_eps.py` — rebuilds ladder config 2 from scratch (deletes and
regenerates its folder, then relaxes the LC with `ensure_lc`), runs the MEEP
`Simulation` and prints whether MEEP subpixel averaging is on
(`MEEP_NO_SUBPIXEL` env var, `simulation.eps_averaging`) and the maximum
$|E_y|$ at `simulation/monitor_2.npz`.

!!! warning "Does not run on the current tree"
    Imports `ladder.ladder` (moved to the GPUmeep repository in commit `1bf5189`,
    2026-07-15) and `class_simulation` / `class_simulation_gpu` (removed from
    the repo root in commit `4d17990`, 2026-07-28), with the root hard-coded as
    `/home/cernez/resevoir`. Kept as a record of the July 2026 GPUmeep-vs-MEEP
    parity work; see [Tests and diagnostics](../../tests.md#diagnostics).

```bash
python diagnostics/debug_eps.py      # no flags
```

**Side effects:** `shutil.rmtree` of the config-2 folder returned by
`build_json(2)`, a new LC relaxation, MEEP outputs in that folder.
