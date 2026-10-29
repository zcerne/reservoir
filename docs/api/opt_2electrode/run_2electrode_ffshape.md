# `opt_2electrode/run_2electrode_ffshape.py`

!!! warning "Legacy campaign"
    See [the common structure and legacy note](run_2electrode_focus.md#common-structure-of-the-run_2electrode_-scripts). Uses `electrostatics_jax`, `class_lc_from_field.LCFromField` and `near2far_2d`.

**One shaped electrode at one potential, far-field steering targets** (design goal recorded in the docstring, user 2026-07-14). The electrode **shape** is the optimisation variable: metal fills $x \le -d(y)$, $d(y)$ a 12-point cubic B-spline recess in $[0, \text{EXT}-1]$, held at one potential $V_0$; ground on the opposite wall; LC everywhere else (the LC-fill variant of [`run_2electrode_lcfill.py`](run_2electrode_lcfill.md)). Optionally $V_0$ is a 13th degree of freedom.

LC walls: soft Rapini–Papoular anchoring, $W$ = `FF_W`, $\varphi_0 = \pi/2$ on the y walls, the winning configuration of the [far-field A/B test](run_2electrode_farfield.md#recorded-results). Cost: the absolute, phase-aware far-field overlap $\lvert\sum_\theta E_{y,\text{far}}\,G(\theta)\rvert^2$ with $G$ a Gaussian at `THETA0_DEG`, width `SIGMA_DEG`.

## Environment

| variable | default | meaning |
|---|---|---|
| `SIGMA_DEG` | `3.0` | target width (degrees) |
| `THETA0_DEG` | `0.0` | target centre (degrees) |
| `FF_W` | `11.1` | anchoring strength (pN/µm) |
| `FF_OPT_V0` | `1` | `1`: $V_0$ is optimised in [0.5, 7.0] V |
| `V0` | `2.75` | fixed $V_0$, and the start value when optimised |
| `FF_INIT` | unset | `ramp`: start from a linear recess ramp tilted toward the target side |
| `TAG` | `ffshape_t<int(THETA0_DEG)>` | `BASE = .../data/twoelectrode/<TAG>` |
| `OPT_MAXEVAL` | `160` | evaluation budget |

Constants: `GAP, EXT, SPAN, NCTRL = 12, 8, 24, 12`, `RES_LC = 4`, `run_until = 70`, far field as in [`run_2electrode_farfield.py`](run_2electrode_farfield.md) (R = 2 mm, ±45°, 361 points).

## Functions

### `_bspline_matrix`

```python
_bspline_matrix(y, lo, hi, n, deg=3) -> ndarray
```

Clamped uniform B-spline basis (an inlined copy of the one in `run_2electrode_lcfill.py`, because that module has import side effects).

### `metal_mask`

```python
metal_mask(coeffs) -> ndarray (nx, ny) bool
```

Metal where $x \le -\operatorname{clip}(B c, 0, \text{EXT}-1)$.

### `solve_poisson`

```python
solve_poisson(metal2d, V0, phi, theta) -> (V, E)
```

Dirichlet $V_0$ on metal, 0 on the `x = GAP` wall; LC $\varepsilon$ from the director; padding $\varepsilon = 5$; periodic in z.

### `relax`

```python
relax(coeffs, V0) -> None
```

Anderson-mixed field ⇌ director loop. A cold start (first evaluation) gets `SCL_MAX_COLD = 24` iterations so the fixed point is converged before the optimiser trusts any cost; warm starts get `SCL_MAX = 10`. Writes `lc_fields.npz` with $\varphi = 0$ in the metal.

### `_far_field`

```python
_far_field(mpath) -> Ey_far
```

As in `run_2electrode_farfield.py`, but the frequency passed to the transfer matrices is the literal `2.0` (= 1/0.5 µm), and only `Ey_far` is returned.

### `evaluate`

```python
evaluate(x) -> (frac, ovl, I, V0)
```

`coeffs = x[:12]`, `V0 = x[12]` if optimised; relax, forward, far field, $I = |E_{y,\text{far}}|^2$.

### `main`

BOBYQA over 12 (+1) variables. Bounds `[0, EXT-1]` per coefficient (+ `[0.5, 7.0]` for $V_0$). Start: flat 4.0 µm recess, or with `FF_INIT=ramp` a ramp $\operatorname{clip}(4 \pm \operatorname{linspace}(-3.5, 3.5), 0, \text{EXT}-1)$ with the sign of `THETA0_DEG` (a symmetric start gives ~zero gradient toward a tilted beam). Resume from the stored best by `ovl`. History keys: `xs`, `frac`, `ovl`, `best_I`, `thetas`.

## Recorded results

From `data/twoelectrode/ffshape_*/opt_history.npz` (160 evaluations each):

| run | target | best ovl | frac at best ovl |
|---|---|---|---|
| `ffshape_t0` | 0° | 4.737 | 0.928 |
| `ffshape_t5_ramp` | 5°, ramp start | 2.11 | 0.328 |
| `ffshape_t10` | 10° | 9.6e-5 | 0.016 |
| `ffshape_t10_ramp` | 10°, ramp start | 0.0425 | 0.028 |
| `ffshape_t20` | 20° | 8.8e-5 | 0.002 |

![Shape-only steering](img/ffshape_comparison.png)

*`data/twoelectrode/ffshape_comparison.png`: shape-only + $V_0$ optimisation per steering angle. Centre (0°) reaches an overlap close to the V(y)-profile result; 10° and 20° stay at ~1e-4 and the beam does not leave 0°.*

Reading (from the figure and the table): with one potential and the shape as the only freedom, the device collimates on axis but does not steer to 10° or 20° within 160 evaluations; the ramp start helps at 5° only partially. This result is not discussed in the vault notes.

Launchers: `_ffshape_t0.sh`, `_ffshape_t5_ramp.sh`, `_ffshape_t10.sh`, `_ffshape_t10_ramp.sh`, `_ffshape_t20.sh` ([launchers](launchers.md)).
