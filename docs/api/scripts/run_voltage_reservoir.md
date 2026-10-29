# `run_voltage_reservoir`

`scripts/run_voltage_reservoir.py` — top-level driver of the retired
voltage-encoded reservoir: voltage input → director → FDTD → sensor. It stitched
`class_voltage_reservoir.VoltageReservoir` (input encoding, Poisson, LC) with
`class_simulation.py --backend gpumeep` (FDTD).

!!! warning "Does not run on the current tree"
    `class_voltage_reservoir.py` and `class_simulation.py` were removed from the
    repo root in commit `4d17990` (2026-07-28, "Strip root to a bare
    focusProject-style SimpleSim wrapper"). The import fails at start-up. Kept
    for reference; the current single-design entry point is
    [`run.py`](../root/run.md).

## Command line (historical)

```bash
python scripts/run_voltage_reservoir.py --path data/test_voltage
python scripts/run_voltage_reservoir.py --path data/test_voltage --voltages '{"y_max":[1,2,3],"x_min":[0]}'
```

| flag | default | meaning |
|---|---|---|
| `--path` | required | design folder |
| `--voltages` | `None` | JSON dict overriding face voltages; unlisted faces keep the JSON values |
| `--skip-fdtd` | off | stop after the director |
| `--precision` | `fp32` | `fp32`/`fp64`, passed to `class_simulation.py` |

The module docstring shows `--voltages 1,-1,2,-2`, which is not JSON and would
fail `json.loads`.

**Stages:** (1) `VoltageReservoir(path).compute(voltages)` → `phi`, `theta`;
(2) [`write_lc_fields`](#write_lc_fields) and `vr.save()`; (3) subprocess
`class_simulation.py --path <path> --backend gpumeep --precision <p> --lc-only`.

## Functions

### `write_lc_fields`

```python
write_lc_fields(folder, vr) -> str
```

Writes `<folder>/simulation/lc_fields.npz` with `phi`, `theta`, `x`, `y`, `z`
(`linspace(-s/2, s/2, n)` per axis from `vr.sizes`, `vr.gshape`), `voltages_flat`, `lc_mode` and one
`voltages_<face>` per electrode face. Raises `RuntimeError` if `compute()` has
not run.

### `main`

```python
main() -> int
```
