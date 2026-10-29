# `opt_2electrode/run_2electrode_focus.py`

The first two-electrode design: **centre-focus optimisation** of a spline voltage profile $V(y)$ on one wall of a 2D LC cell, ground plane on the opposite wall.

!!! warning "Legacy campaign: does not run on this branch"
    All `opt_2electrode/` scripts were written for the July 2026 engine and import modules that were removed on 2026-07-28 (commit `4d17990`): `class_voltage_reservoir.VoltageReservoir` and `class_simulation.Simulation` (with `.run_simulation()`), and, in some scripts, `electrostatics_jax`, `class_lc_from_field.LCFromField` and `near2far_2d`. They also read `<BASE>/simulation/monitor_2.npz`, the pre-SimpleSim output layout. They are documented as the record of the campaign of 2026-07-13/14; the results are in `data/twoelectrode/` (see [Examples → Two-electrode optimisation](../../examples/two-electrode.md)).

## Common structure of the `run_2electrode_*` scripts

All eight scripts share this layout:

1. **Constants and a design dict `cfg`** at module level, written to `<BASE>/simulation_data.json` **at import time** (with `<BASE>/simulation/` created). The cell is 2D, light along +x: `[PML 1.5] guide_1 (air, 0.5 µm) | LC reservoir | guide_2 (air, 5 µm) | [PML 1.5]`, FDTD resolution 40, `run_until` 60 or 70, pulsed `Ey` source at λ = 0.5 µm (FWHM 20 fs) across the full span, `solver: "gpumeep"`. LC: `n_o = 1.52`, `n_e = 1.71`, $K_1, K_2, K_3$ = 11.1, 2.0, 17.1 pN, $\varepsilon_\perp^{dc} = 5$, $\Delta\varepsilon^{dc} = 10$, LC grid 4 points/µm, graded y padding for the Poisson solve.
2. **Self-consistent field ⇌ director loop** with Anderson type-I mixing (depth `SCL_DEPTH = 5`): $\varphi_{k+1} = G(\varphi_k)$ with $G$ = LC relax(E(Poisson($\varepsilon(\varphi_k)$))). Stops when $\lVert\varphi_\text{new}-\varphi\rVert/\lVert\varphi_\text{new}\rVert <$ `SCL_TOL = 1e-4` or after `SCL_MAX` iterations. The previous evaluation's $\varphi$ is the warm start (`_phi_warm`).
3. The relaxed `phi`, `theta` (+ `x`, `y`, `z` axes) are written to `<BASE>/simulation/lc_fields.npz`; one GPUmeep forward runs; the cost is computed from `monitor_2`.
4. **nlopt `LN_BOBYQA`** (derivative-free, bounded), `OPT_MAXEVAL` evaluations. After every evaluation the whole history is rewritten to `<BASE>/opt_history.npz`. On start, if that file exists, the optimiser starts from its best entry ("resume").

!!! warning "Resume overwrites the history"
    Except in `run_2electrode_discrete.py`, the in-memory history starts empty on every launch. A resumed run therefore **replaces** `opt_history.npz` with only the new evaluations. For example `data/twoelectrode/focus12/opt_history.npz` holds a single evaluation (frac 0.3056), the record of the 0.306 result. Also, the stored `best_I` is the **latest** evaluation's intensity, not the best one's.

!!! note "`BASE` path"
    `BASE = <dir of the script>/data/twoelectrode/<tag>`. The scripts were moved into `opt_2electrode/` on 2026-07-15 (commit `ecfe8c0`), after the campaign, so `BASE` now resolves to `opt_2electrode/data/twoelectrode/<tag>`, not the repo-level `data/twoelectrode/<tag>` that holds the results.

## This script

| constant | value | meaning |
|---|---|---|
| `GAP, SPAN` | 12.0, 24.0 µm | LC cell x × y |
| `NCTRL` | 12 | spline control points (cubic, `face: x_min`, ground `x_max`) |
| `VMAX` | 3.5 V | upper bound per control point |
| `CENTER_BAND` | 2.0 µm | $\lvert y\rvert \le$ band counts as focused |
| `BASE` | `.../data/twoelectrode/focus12` | |
| LC walls | free | `boundary_conditions: ["free","free","free"]` |
| `monitor_2` | 1Ddft at the **right edge** of guide_2, 5 µm behind the cell | |

The docstring says "air guide 10 µm" and "sensor at guide_2 CENTER"; the `cfg` has a 5 µm guide_2 and the monitor at its right edge.

**Cost** = $1 - \sum_{|y|\le 2} I / \sum I$ with $I = |E_y|^2$ at the sensor.

## Functions

### `_anderson_scl`

```python
_anderson_scl(coeffs, phi0) -> (phi, theta, n_iter, err)
```

Sets the spline voltages (`electrodes.set_voltages(spline=coeffs)`), runs the Anderson loop from `phi0` (zeros if `None`, `theta = π/2`), stores `V, E, phi, theta` on the `VoltageReservoir`, and returns the fixed point, the iteration count and the last relative change.

### `lc_from_coeffs`

```python
lc_from_coeffs(coeffs) -> None
```

Runs `_anderson_scl` from the warm start, prints the convergence, updates the warm start, writes `lc_fields.npz`.

### `forward`

```python
forward() -> np.ndarray
```

Runs `class_simulation.Simulation(BASE, backend="gpumeep").run_simulation()` and returns $|E_y|^2$ of `monitor_2.npz` (first frequency row).

### `cost`

```python
cost(coeffs, grad=None) -> float
```

`lc_from_coeffs` → `forward` → cost; appends to `_history` and writes `opt_history.npz` (`coeffs`, `cost`, `frac`, `best_I`, `y`).

### `main`

BOBYQA over 12 coefficients in `[0, VMAX]`, start `1.5` V everywhere (or the best stored entry), `OPT_MAXEVAL` default **120**. If `nlopt` is not importable it falls back to `scipy.optimize.minimize(method="Powell")` with the same bounds. Prints the best `frac_center`.

## Environment

| variable | default | meaning |
|---|---|---|
| `OPT_MAXEVAL` | `120` | evaluation budget |

## Recorded result

Near-field standings for the 12 × 24 µm gap (BO Chat Notes, 2026-07-13/14): spline $V(y)$ **0.306** (this script's box target) > fingers8 0.2252 > discrete strip 0.2146 > LC-fill 0.204 > anchored ≤ 0.172 > uniform 0.157. The later scripts use a Gaussian target ($\sigma = 1.5$ µm), so their numbers are not on the same scale as the box-target 0.306.
