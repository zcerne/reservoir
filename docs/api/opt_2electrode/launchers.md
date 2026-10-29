# `opt_2electrode/` launchers

Twelve one-line bash launchers, one per optimisation run of the July 2026 two-electrode campaign. Each one

```bash
cd /home/cernez/resevoir
export JAX_PLATFORMS=cuda,cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export GPUMEEP_PATH=/home/cernez/GPUmeep/src
export <run-specific variables>
exec /home/cernez/micromamba/envs/pmp/bin/python opt_2electrode/<script>.py >> _<name>.log 2>&1
```

`/home/cernez/...` is the smaug/Orion CephFS home and its `pmp` env, so these run on a smaug GPU. The log goes to `/home/cernez/resevoir/_<name>.log`. The `exec` runs in the foreground; start them detached (e.g. `setsid nohup bash _ff_frac.sh &`).

!!! warning
    The scripts they start are legacy and do not run on this branch (see [the common structure note](run_2electrode_focus.md#common-structure-of-the-run_2electrode_-scripts)).

| launcher | script | variables |
|---|---|---|
| `_ff_frac.sh` | `run_2electrode_farfield.py` | `FF_COST=fraction TAG=ff_frac SIGMA_DEG=3.0 OPT_MAXEVAL=160` |
| `_ff_ovl.sh` | `run_2electrode_farfield.py` | `FF_COST=overlap TAG=ff_ovl OPT_MAXEVAL=160` (σ annealed 12→3°) |
| `_ff_ovl3.sh` | `run_2electrode_farfield.py` | `FF_COST=overlap FF_ANNEAL=0 SIGMA_DEG=3.0 TAG=ff_ovl3 OPT_MAXEVAL=160` |
| `_ff_ovl3_soft.sh` | `run_2electrode_farfield.py` | as `_ff_ovl3` + `FF_ANCHOR=soft FF_W=11.1 VMAX=7.0 TAG=ff_ovl3_soft` |
| `_ff_t10_soft.sh` | `run_2electrode_farfield.py` | as `_ff_ovl3_soft` + `THETA0_DEG=10.0 TAG=ff_t10_soft` |
| `_ff_t20_soft.sh` | `run_2electrode_farfield.py` | as `_ff_ovl3_soft` + `THETA0_DEG=20.0 TAG=ff_t20_soft` |
| `_ffshape_t0.sh` | `run_2electrode_ffshape.py` | `THETA0_DEG=0.0 SIGMA_DEG=3.0 FF_W=11.1 FF_OPT_V0=1 TAG=ffshape_t0 OPT_MAXEVAL=160` |
| `_ffshape_t5_ramp.sh` | `run_2electrode_ffshape.py` | `THETA0_DEG=5.0 ... FF_INIT=ramp TAG=ffshape_t5_ramp` |
| `_ffshape_t10.sh` | `run_2electrode_ffshape.py` | `THETA0_DEG=10.0 ... TAG=ffshape_t10` |
| `_ffshape_t10_ramp.sh` | `run_2electrode_ffshape.py` | `THETA0_DEG=10.0 ... FF_INIT=ramp TAG=ffshape_t10_ramp` |
| `_ffshape_t20.sh` | `run_2electrode_ffshape.py` | `THETA0_DEG=20.0 ... TAG=ffshape_t20` |
| `_fingers8.sh` | `run_2electrode_fingers.py` | `OPT_MAXEVAL=150` |

`...` = `SIGMA_DEG=3.0 FF_W=11.1 FF_OPT_V0=1 OPT_MAXEVAL=160`. There are no launchers for the focus, discrete and LC-fill runs.
