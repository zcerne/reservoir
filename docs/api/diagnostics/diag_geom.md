# `diag_geom`

`diagnostics/diag_geom.py` — dumps the mirror layer positions and the
`monitor_2` position in both engines for ladder config 4: MEEP mirror
`front_edge`, direction, layer count, first 4 layer sizes and the sensor
centre/size; GPUmeep mirror `x_start_meep`, `size_x`, first 4 layers
`(x0, x1, n)` from `_mirror_layers`, `monitor_2` `center_x_meep`/`size_y_meep`;
and both `cell_x`. Imports from the current directory (`sys.path.insert(0, ".")`),
so run it from the old repo root.

!!! warning "Does not run on the current tree"
    Imports `ladder.ladder` (moved to the GPUmeep repository in commit `1bf5189`,
    2026-07-15) and `class_simulation` / `class_simulation_gpu` (removed from
    the repo root in commit `4d17990`, 2026-07-28), with the root hard-coded as
    `/home/cernez/resevoir`. Kept as a record of the July 2026 GPUmeep-vs-MEEP
    parity work; see [Tests and diagnostics](../../tests.md#diagnostics).
