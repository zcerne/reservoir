# `simplesim_gain_test.py`

!!! warning "Legacy: does not run on this branch"
    It imports `ReservoirSimulation` from `class_simulation`, which was removed on 2026-07-28 (commit `4d17990`, "Strip root to a bare focusProject-style SimpleSim wrapper"). The same measurement with the current code is two [`_run_pumponly.py`](run_pumponly.md)-style runs, or two `simplesim.Simulation` runs with `overrides`, as sketched below.

**Purpose.** A pump-on/off gain check written for the first SimpleSim-based engine: design `data/lasing_testing/02_adding_pump`, signal level 10 on two strips, pump amplitude 200 (on) vs 0 (off). Prints

```
[simplesim-gain] level=10  out_on=<...>  out_off=<...>  gain=<...>
```

The script `chdir`s to its own directory, so the design path is relative to the repo root.

## Functions

### `run_one`

```python
run_one(pump_amp, suffix) -> float
```

Builds the simulation with `overrides={"source_1": {"amplitude": [level, level]}, "source_pump": {"amplitude": pump_amp}}`, relaxes, runs with `out_name=f"simplesim_test_{suffix}"`, then loads `<path>/simplesim_test_<suffix>/monitor_2_<suffix>.npz` and returns the norm of `[Ey, Ex]` (`Ex` taken as zeros if absent). If the file is missing it lists the directory, then fails on the load.

## The same check with the current API

```python
import run; run._ensure_simplesim()
from simplesim import Simulation
import numpy as np, os

path, level = "data/lasing_testing/02_adding_pump", 10.0
norms = {}
for tag, pump in (("on", 200.0), ("off", 0.0)):
    sim = Simulation(path, backend="gpumeep", suffix=tag,
                     overrides={"source_1": {"amplitude": [level, level]},
                                "source_pump": {"amplitude": pump}})
    sim.relax(); sim.run()
    m2 = np.load(os.path.join(path, "simulation_gpumeep", f"monitor_2_{tag}.npz"))
    norms[tag] = np.linalg.norm(np.concatenate([m2["Ey"].ravel(), m2["Ex"].ravel()]))
print("gain", norms["on"] / norms["off"])
```

This sketch follows the SimpleSim output naming (`simulation_<backend>/<sensor>_<suffix>.npz`); it has not been run for this page.
