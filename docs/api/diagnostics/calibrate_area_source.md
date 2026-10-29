# `calibrate_area_source`

`diagnostics/calibrate_area_source.py` — calibrates GPUmeep's **area (volume)
source** scale against MEEP. The line-source scale `0.390625·res` over-injects
an area source (the pump), because a volume current is not N stacked plane
sources. Both engines inject the same `Ez` area source (3 × 3 µm square,
centred; frequency $1/0.53$, width 2, cutoff 5) in vacuum (14 × 10 µm cell,
2 µm PML, resolution 40), and $|E_z|$ is compared **inside the source region**
(`MEASURE_IN_REGION = True`) — the field that inverts the medium — rather than
downstream.

## Command line

```bash
python diagnostics/calibrate_area_source.py
```

Env: `GPUMEEP_PATH` (default `/home/cernez/GPUmeep/src`); needs `meep` and
`jax`; enables JAX x64. GPUmeep side: `make_cpml_full_2d`, `zero_fields_full`,
`step_2d_full` with the current added per step as
`Ez += -dt · area_scale · J(t) · mask`, `area_scale = LINE_SCALE · dx`.
Prints the region-mean and max $|E_z|$ of both, the correction
`MEEP/gpumeep` (mean), the corrected area scale `LINE_SCALE·dx·ratio`, and the
in-region shape correlation. Writes nothing.

## Functions

| function | what it does |
|---|---|
| `run_meep()` | MEEP area source with a DFT box over the source region; returns $\lvert E_z\rvert$ |
| `run_gpu(area_scale)` | GPUmeep loop; returns $\lvert E_z\rvert$ in the same region |

The module constant `probe_x` is defined but unused.
