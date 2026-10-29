# `pump_on_off_gain.py`

!!! warning "Legacy: does not run on this branch"
    It imports `SimulationGPU` from `class_simulation_gpu`, which was retired on 2026-07-27 (commit `5c7382a`, "Retire class_simulation_gpu.py"). It is kept as a record of the measurement. The current way to run a design with the pump silenced is [`_run_pumponly.py`](run_pumponly.md); a pump-on/pump-off pair can be made with two runs of it (or of [`run.py`](run.md)) under different `--suffix` values.

**Purpose.** Measures the pump-induced gain of a dye design: for each signal level, one run with the pump at `--pump` and one with the pump at 0, and prints $\text{gain} = \lVert\text{out}_\text{on}\rVert / \lVert\text{out}_\text{off}\rVert$, where the norm runs over the concatenated `Ey` and `Ex` of `monitor_2.npz`.

## CLI

| flag | default | meaning |
|---|---|---|
| `--path` | — (required) | design folder |
| `--levels` | — (required) | comma-separated signal levels |
| `--pump` | `200.0` | pump amplitude for the "on" run |

Environment: `GPUMEEP_PATH` must be set (the script does `sys.path.insert(0, os.environ["GPUMEEP_PATH"])`; a missing variable raises `KeyError`).

## Functions

### `run_one`

```python
run_one(level, pump_amp) -> float
```

Builds `SimulationGPU(folder_path=args.path)`, sets `amp_override = {"source_1": [level, level], "source_pump": [pump_amp]}` (two signal strips), runs, and returns the norm of `[Ey, Ex]` from `<simulation dir>/monitor_2.npz`.

## Output

One line per level on stdout:

```
[pump-gain] level=<lv>  out_pump_on=<...>  out_pump_off=<...>  gain=<...>
```

No file is written by the script itself.

See also [`pump_on_off_gain_singleline.py`](pump_on_off_gain_singleline.md) (one full-height strip) and [Theory → gain](../../theory/reservoir-computing.md#gain-dye-blocks-and-pump-onoff).
