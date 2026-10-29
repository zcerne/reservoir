# Two-electrode optimisation

This walk-through reconstructs the two-electrode campaign of 2026-07-13/14 from its scripts (`opt_2electrode/`) and stored results (`data/twoelectrode/`). The question: with one electrode on each wall of a 12 × 24 µm LC cell, how well can the **voltage profile** or the **electrode shape** steer the transmitted light?

!!! warning "Legacy code"
    The `opt_2electrode/` scripts import the voltage-reservoir engine (`class_voltage_reservoir`, `class_simulation`, `electrostatics_jax`, `class_lc_from_field`) removed on 2026-07-28. They do not run on this branch. The design, the algorithm and the results are documented here; re-running needs a port to SimpleSim + LCrelax (LCrelax has an electrostatics module and spline voltages). See the [common structure](../api/opt_2electrode/run_2electrode_focus.md#common-structure-of-the-run_2electrode_-scripts).

## 1. The cell

```
 x →   PML 1.5 | guide_1 air 0.5 | LC cell 12 (GAP) × 24 (SPAN) | guide_2 air 5 | PML 1.5
              source (pulsed Ey, λ 0.5 µm)                         monitor_2
       electrode on x_min wall  ── E field across the gap ──  ground plane on x_max wall
```

- LC: $n_o$ = 1.52, $n_e$ = 1.71, $K_1, K_2, K_3$ = 11.1, 2.0, 17.1 pN, $\varepsilon_\perp^{dc}$ = 5, $\Delta\varepsilon^{dc}$ = 10, grid 4 points/µm, graded y padding so the Poisson walls are far away.
- FDTD: resolution 40, `run_until` 60–70, GPUmeep.
- Free LC walls unless the run uses anchoring: hard ($\varphi = \pi/2$ pinned on the y walls) or soft (Rapini–Papoular, $W$ = 11.1 pN/µm, i.e. extrapolation length $K_1/W$ = 1 µm).

## 2. One evaluation

```mermaid
flowchart LR
    C["control vector<br/>(12 spline voltages,<br/>8 finger voltages,<br/>strip bits, or recess shape)"] --> P["Poisson solve<br/>V, E with ε(φ)"]
    P --> L["LC relax<br/>φ(E)"]
    L -->|"Anderson mixing,<br/>until Δφ/φ < 1e-4"| P
    L --> W["lc_fields.npz"]
    W --> F["GPUmeep FDTD"]
    F --> N["monitor_2: near-field line<br/>or 2Ddft strip → near2far (R = 2 mm)"]
    N --> J["cost"]
```

The field changes the director and the director changes the dielectric tensor that shapes the field, so each evaluation iterates Poisson ⇌ LC to a fixed point, warm-started from the previous evaluation. Then one FDTD run and the cost. The optimiser is nlopt BOBYQA (derivative-free, bounded), 120–160 evaluations.

Costs:

| target | cost | used by |
|---|---|---|
| near-field box | $1 - \sum_{\lvert y\rvert\le 2} I/\sum I$ at the sensor 5 µm behind the cell | `focus` |
| near-field Gaussian | $1 - \sum I G/\sum I$, $G = e^{-y^2/2\sigma^2}$, σ = 1.5 µm | `focus_anchored`, `focus_sym`, `discrete`, `fingers`, `lcfill` |
| far-field fraction | $1 - \sum I G/\sum I$ in angle, σ = 3° | `farfield` with `FF_COST=fraction` |
| far-field overlap | $-\lvert\sum_\theta E_{y,\text{far}} G(\theta)\rvert^2$ (phase-aware, absolute) | `farfield` with `FF_COST=overlap`, `ffshape` |

## 3. Near-field focusing

Recorded standings (BO Chat Notes, 2026-07-13/14; stored histories in `data/twoelectrode/`):

| design | script | best focus fraction |
|---|---|---|
| spline $V(y)$, 12 control points, free walls (box target) | [`run_2electrode_focus.py`](../api/opt_2electrode/run_2electrode_focus.md) | **0.306** |
| 8-finger comb, per-finger voltages | [`run_2electrode_fingers.py`](../api/opt_2electrode/run_2electrode_fingers.md) | 0.2252 |
| one contiguous strip, exhaustive over 78 placements, free walls | [`run_2electrode_discrete.py`](../api/opt_2electrode/run_2electrode_discrete.md) | 0.2146 |
| shaped electrode embedded in LC | [`run_2electrode_lcfill.py`](../api/opt_2electrode/run_2electrode_lcfill.md) | 0.204 |
| anchored variants | `focus_anchored`, `discrete` anchored | ≤ 0.172 |
| uniform voltage | — | 0.157 |

Two physical findings came out of this stage:

- **Field strength.** Embedding the electrode in LC instead of an air recess raises the mean field in the LC region 4.1× (0.0367 → 0.1496 V/µm, `lcfill_compare`).
- **The optical path ceiling.** The largest optical path difference the cell can impose is $\Delta n\cdot\text{GAP} \approx 0.19 \times 12 \approx 2.3$ µm. A full lens over the 24 µm aperture at $f$ = 5 µm needs ~8 µm, so near-field focusing was bound to stay weak. A proper lens needs a gap ≥ 42 µm (at $f$ = 5) or $f \approx 30$ µm (at gap 12). The 2.3 µm stroke fits angular shaping of a few degrees, which led to far-field targets.

## 4. Far-field targets

[`run_2electrode_farfield.py`](../api/opt_2electrode/run_2electrode_farfield.md) records the near field on a thin 2Ddft strip at the centre of the exit guide and projects it with GPUmeep's MEEP-exact 2D near-to-far transform onto a 2 mm arc, θ ∈ ±45°, 361 points. The projection costs no extra FDTD.

```bash
# the launcher of the decisive A/B pair (smaug, legacy)
bash opt_2electrode/_ff_ovl3.sh        # overlap, σ = 3°, free walls
bash opt_2electrode/_ff_ovl3_soft.sh   # overlap, σ = 3°, soft anchoring W = 11.1, VMAX 7
```

| run | result | reading (BO Chat Notes) |
|---|---|---|
| `ff_frac` (fraction cost) | 0.9278 at flat 1 V → **0.9405** | a near-uniform V is already almost optimal for collimation |
| `ff_ovl` (overlap, σ annealed 12 → 8 → 5 → 3°) | frac 0.49 at the 3° endpoint | negative: the early wide target pulled the design into a structured basin |
| `ff_ovl3` (overlap, 3°, free) | ovl 5.456, frac 0.611 | |
| `ff_ovl3_soft` (overlap, 3°, soft anchoring) | ovl 5.427, frac **0.926** | in-lobe power 0.994 vs 0.631 (1.58×), one clean lobe, converged faster using ~2.3 of 7 V |

![Free vs soft-anchored walls](img/ff_anchoring_AB.png)

*`data/twoelectrode/ff_anchoring_AB.png`. Left: overlap per evaluation. Middle: best far fields; the free-wall design sprays side lobes, the anchored one is a single lobe. Right: best control voltages.*

Why anchoring helps (the note's physics argument): with free walls the director has a degenerate zero-torque state and only the field direction imprints contrast; anchoring restores the balance between elastic and dielectric torque, so the voltage maps to a continuous tilt. Soft anchoring brings back a Fréedericksz threshold (~0.56 V), and in 3D plate anchoring would be stiffer than these 2D side walls.

## 5. Steering with the electrode shape

[`run_2electrode_ffshape.py`](../api/opt_2electrode/run_2electrode_ffshape.md): one connected electrode at one potential, the recess shape $d(y)$ (12 spline coefficients) plus $V_0$ as variables, soft anchoring, overlap cost with the target centred at θ₀.

| run | target | best overlap | in-target fraction |
|---|---|---|---|
| `ffshape_t0` | 0° | 4.737 | 0.928 |
| `ffshape_t5_ramp` | 5°, tilted start | 2.11 | 0.33 |
| `ffshape_t10`, `ffshape_t10_ramp` | 10° | 1e-4, 0.04 | ≤ 0.03 |
| `ffshape_t20` | 20° | 9e-5 | 0.002 |

![Shape-only steering](img/ffshape_comparison.png)

*`data/twoelectrode/ffshape_comparison.png`: on axis the shape design almost matches the V(y) design; at 10° and 20° the beam stays at 0°.*

From the stored histories: shape alone at one potential collimates on axis but did not steer to 10° or 20° in 160 evaluations; a tilted (ramp) start reached only partial steering at 5°. The notes do not discuss this run.

## Reading the stored histories

```python
import numpy as np
h = np.load("data/twoelectrode/ff_ovl3_soft/opt_history.npz")
i = int(h["ovl"].argmax())
print(len(h["ovl"]), h["ovl"][i], h["frac"][i], np.round(h["volts"][i], 2))
```

Keys per script are listed in [Data and designs](../user-guide/data-and-designs.md#optimisation-histories-datatwoelectrode). `best_I` is the last evaluation's profile, and a resumed run overwrote its history with only the new evaluations (`focus12` holds a single entry).
