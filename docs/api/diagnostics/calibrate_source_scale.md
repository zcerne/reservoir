# `calibrate_source_scale`

`diagnostics/calibrate_source_scale.py` — measures the absolute scale of
GPUmeep's current-source injection ($E \mathrel{+}= -dt\,\varepsilon^{-1}J$)
against MEEP in vacuum. The STED/dye gain is nonlinear, so the absolute field
level sets the saturation and a global scale is not free.

Both engines inject the same plane `Ey` `GaussianSource` (frequency $1/0.55$,
width 2, cutoff 5, amplitude 1) at $x=-S_x/2+2.5$ over the non-PML height, in a
$12\times8$ µm cell with 2 µm PML; a DFT line probe at $x=S_x/2-2.5$ records
$|E_y|$ at the source frequency (MEEP convention $F(\omega)=\sum f\,e^{i\omega t}dt$,
no $1/N$). GPUmeep side: raw `fdtd_2d` kernels (`Grid2D`, `courant_dt_2d(…, 0.5)`,
`make_cpml_2d`, `Aniso2DYee` vacuum, `CurrentSource2D`, `step_2d`) in a Python
time loop.

## Command line

```bash
CAL_RES=40 python diagnostics/calibrate_source_scale.py
```

| env var | default | meaning |
|---|---|---|
| `CAL_RES` | `40` | resolution (pixels/µm) |
| `GPUMEEP_PATH` | `/home/cernez/GPUmeep/src` | GPUmeep `src/` put on `sys.path` |

Needs an env with **both** `meep` and `jax` (the docstring says: run on smaug,
`pmp` env). Enables JAX x64. Prints MEEP and GPUmeep max/mean $|E_y|$, the
ratio `SOURCE SCALE (MEEP/gpumeep)`, the reference values $0.5/dt$ and $1/dt$,
and the profile correlation. Writes nothing.

## Functions

| function | what it does |
|---|---|
| `run_meep()` | MEEP run, returns $\lvert E_y\rvert$ along the probe line |
| `run_gpumeep()` | GPUmeep run, returns $\lvert E_y\rvert$ on the same span |

The `fdtd_2d` names it uses still exist in the GPUmeep source (checked by
grep), but the current GPUmeep API is `gpumeep.Simulation`, which matches MEEP
directly; this script is a record of the early calibration.
