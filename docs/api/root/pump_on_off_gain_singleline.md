# `pump_on_off_gain_singleline.py`

!!! warning "Legacy: does not run on this branch"
    Same dependency as [`pump_on_off_gain.py`](pump_on_off_gain.md): it imports `class_simulation_gpu.SimulationGPU`, retired on 2026-07-27 (commit `5c7382a`).

Identical to [`pump_on_off_gain.py`](pump_on_off_gain.md) except for the signal source: `amp_override = {"source_1": [level], "source_pump": [pump_amp]}`. A one-element amplitude list makes **one** strip spanning the full source height (the code comment says 10 µm for the design it was written for), i.e. one continuous line source instead of the two-strip split.

## CLI

| flag | default | meaning |
|---|---|---|
| `--path` | — (required) | design folder |
| `--levels` | — (required) | comma-separated signal levels |
| `--pump` | `200.0` | pump amplitude for the "on" run |

Needs `GPUMEEP_PATH`.

## Functions

### `run_one`

```python
run_one(level, pump_amp) -> float
```

As in `pump_on_off_gain.py`, with the single-strip override. Returns the norm of `[Ey, Ex]` of `monitor_2.npz`.

## Output

```
[single-line-gain] level=<lv>  out_pump_on=<...>  out_pump_off=<...>  gain=<...>
```
