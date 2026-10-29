# `opt_2electrode/run_2electrode_lcfill.py`

!!! warning "Legacy campaign"
    See [the common structure and legacy note](run_2electrode_focus.md#common-structure-of-the-run_2electrode_-scripts). This script builds its own Poisson problem with `electrostatics_jax` and relaxes with `class_lc_from_field.LCFromField`, both removed from the repo root.

**A shaped electrode embedded in LC** (no air recess): true geometry encoding. Domain $x \in [-\text{EXT}, \text{GAP}]$, $y \in [-\text{SPAN}/2, \text{SPAN}/2]$:

- a conductor at $V_0$ fills $x \le -d(y)$, $d(y) = \sum_k c_k B_k(y)$ (cubic clamped B-spline, 12 coefficients in $[0, \text{EXT}-1]$); a single connected piece by construction;
- LC fills everything else (no air divider);
- ground plane at $x = \text{GAP}$; graded y walls in the Poisson solve.

Optically the electrode body is treated as index-matched ITO-on-glass: uniform director $\varphi = 0$ (index $n_o$ for Ey light), "stated approximation" in the docstring. The FDTD reservoir spans the whole extended domain (`SX = EXT + GAP = 20` µm).

| constant | value |
|---|---|
| `GAP, EXT, SPAN, NCTRL` | 12, 8, 24, 12 |
| `V0` | 2.75 V |
| `TARGET_SIGMA` | 1.5 µm |
| `RES_LC` | 4 points/µm (grid 81 × 97 × 5) |
| `BASE` | `.../data/twoelectrode/lcfill_<MODE>` |

## Environment

| variable | default | meaning |
|---|---|---|
| `MODE` | `optimize` | `compare`: one shape evaluated with (a) air around the metal and (b) LC everywhere. `optimize`: BOBYQA over the 12 recess coefficients |
| `OPT_MAXEVAL` | `120` | budget for `optimize` |

## Functions

### `_bspline_matrix`

```python
_bspline_matrix(y, lo, hi, n, deg=3) -> ndarray (len(y), n)
```

Clamped uniform B-spline basis by the Cox–de Boor recursion; `y` is clipped to `[lo, hi]`.

### `metal_mask`

```python
metal_mask(coeffs) -> ndarray (nx, ny) bool
```

`d = clip(B @ coeffs, 0, EXT-1)`; metal where `x ≤ -d(y)`.

### `solve_poisson`

```python
solve_poisson(metal2d, lc_everywhere, phi, theta) -> (V, E)
```

Dirichlet $V_0$ on metal cells and 0 on the `x = GAP` wall (all y including padding). $\varepsilon$ = diagonal LC tensor from the director ($\varepsilon_\perp = 5$, $\Delta\varepsilon = 10$). Padding region $\varepsilon = 5$ when `lc_everywhere`; otherwise the non-metal $x<0$ region and the padding get $\varepsilon = 1$ (air case). Periodic in z, `rtol 1e-7`, `maxiter 20000`. Returns V and E on the core grid.

### `relax`

```python
relax(coeffs, lc_everywhere=True) -> (phi, E, m2)
```

Plain fixed-point loop (no Anderson mixing), `SCL_MAX = 10`, `SCL_TOL = 1e-4`, warm-started. Writes `lc_fields.npz` with $\varphi = 0$ inside the metal.

### `forward`

```python
forward() -> (frac, I, y)
```

GPUmeep run, Gaussian `frac` of $|E_y|^2$ at `monitor_2`.

### `evaluate`

```python
evaluate(coeffs, lc_everywhere=True, tag="") -> float
```

`relax` + `forward`; also the LC-region field metric `Elc` = mean $\lvert E_{xy}\rvert$ over $x \ge 0$ at the middle z-slice. Saves `coeffs`, `frac`, `Elc`, `best_I`, `y` to `opt_history.npz`. Returns `frac`.

### `main`

`compare`: maps a hard-coded optimised spline-V design (12 control voltages $V_k$) to a recess via $d_k = \text{GAP}\,(\max V/V_k - 1)$ clipped to $[0, \text{EXT}-1]$, then evaluates it with air and with LC fill. (The docstring writes $d = \text{GAP}(V_0/V(y) - 1)$; the code uses $\max_k V_k$ in place of $V_0$.)
`optimize`: BOBYQA over 12 coefficients in $[0, \text{EXT}-1]$ from 4.0 (or the stored best), cost `1 - frac`.

## Recorded results

| run | result |
|---|---|
| `lcfill_compare` | `Elc` air 0.0367 V/µm vs LC-fill 0.1496 V/µm (×4.1), best frac 0.216 |
| `lcfill_optimize` | 120 evaluations, best frac 0.2040 |

(from `data/twoelectrode/lcfill_*/opt_history.npz`). The ×4.1 field gain is the "LC-fill variant — 4.1× field gain" cited in [`run_2electrode_ffshape.py`](run_2electrode_ffshape.md).
