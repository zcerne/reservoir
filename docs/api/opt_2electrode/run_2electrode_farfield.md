# `opt_2electrode/run_2electrode_farfield.py`

!!! warning "Legacy campaign"
    See [the common structure and legacy note](run_2electrode_focus.md#common-structure-of-the-run_2electrode_-scripts). The far-field projection also needs `near2far_2d` importable (GPUmeep's `src/near2far_2d.py`); the launchers export `GPUMEEP_PATH` but do not put it on `PYTHONPATH`.

**Spline $V(y)$ electrode with a far-field target.** Same cell as the 0.306 design ([`run_2electrode_focus.py`](run_2electrode_focus.md)): spline voltage on `x_min`, ground on `x_max`, 12 × 24 µm gap. The near field is recorded on a thin 2Ddft strip at the **centre** of the 5 µm exit guide (2.5 µm from the cell and from the PML) and projected with GPUmeep's MEEP-exact near-to-far transform (2D Green's function, Hankel $H^{(1)}$) to a semicircle at $R$ = 2 mm, $\theta \in [-45°, 45°]$, 361 points.

Why the far field (BO Chat Notes, 2026-07-13/14): the maximum optical path difference the cell can impose is $\Delta n\cdot\text{GAP} \approx 0.19 \times 12 \approx 2.3$ µm, while a full lens over the 24 µm aperture at $f$ = 5 µm needs ~8 µm. Angular shaping (~5°) matches the available stroke, and the analytic projection costs no extra FDTD.

## Environment

| variable | default | meaning |
|---|---|---|
| `FF_COST` | `fraction` | `fraction`: cost $1 - \sum I G/\sum I$. `overlap`: cost $-\lvert\sum_\theta E_{y,\text{far}}\,G(\theta)\rvert^2$ (phase-aware, unnormalised; $G$ a real Gaussian amplitude) |
| `TAG` | `ff_<first 4 letters of FF_COST>` | `BASE = .../data/twoelectrode/<TAG>` |
| `VMAX` | `3.5` | upper bound per control voltage |
| `SIGMA_DEG` | `3.0` | target Gaussian width in θ (degrees) |
| `THETA0_DEG` | `0.0` | target centre (steering angle) |
| `FF_ANNEAL` | `1` | with `overlap`: `1` anneals σ through `ANNEAL = [12, 8, 5, 3]`° in equal evaluation blocks; anything else uses `SIGMA_DEG` throughout |
| `FF_ANCHOR` | `free` | `soft`: Rapini–Papoular soft anchoring $\varphi_0 = \pi/2$ on the y walls (`fwdbwd_relax`, `face_phi`, `face_anchor_W`) |
| `FF_W` | `11.1` | anchoring strength W in pN/µm (11.1 = $K_1$/1 µm, extrapolation length 1 µm) |
| `OPT_MAXEVAL` | `160` | total evaluation budget |

Far-field geometry constants: `R_FAR = 2000` µm, `N_TH = 361`, `TH_MAX = 45°`; far points measured from the cell exit `X_EXIT`; line column at `X_LINE` (guide_2 centre).

## Functions

### `_anderson_scl`

```python
_anderson_scl(coeffs, phi0) -> (phi, theta)
```

Spline voltages, Anderson loop (`SCL_MAX = 12`).

### `_far_field`

```python
_far_field(mpath) -> (Ex_far, Ey_far, Hz_far)
```

Loads the 2Ddft strip npz (`Ey`, `Hz`, `i_lo`, `j_lo`). On the first call it builds the transfer matrices with `near2far_2d.transfer_matrices_line_x(FAR_PTS, x_line, ys, dx, dx, 1/λ)` and caches the `[0, 1, 5]` (Ex, Ey, Hz) columns. Then `near2far_2d.farfield_line_x(T_E, T_H, Ey[k], Hz[k-1], Hz[k])` on the strip column `k` that sits on `X_LINE` (asserts `0 < k < ni-1`).

### `evaluate`

```python
evaluate(coeffs, sigma_deg) -> (frac, ovl, I, Ey_f)
```

Relax, write `lc_fields.npz`, GPUmeep forward, far field; $I = |E_x|^2 + |E_y|^2$, `frac` $= \sum IG/\sum I$, `ovl` $= \lvert\sum E_y G\rvert^2$ with $G = \exp(-(\theta-\theta_0)^2/2\sigma^2)$.

### `main`

`run_block(x0, sigma_deg, n_ev)`: one BOBYQA run over 12 coefficients in `[0, VMAX]`. Each evaluation appends `(volts, frac, ovl, sigma)` and rewrites `opt_history.npz` (`volts`, `frac`, `ovl`, `sig`, `best_I`, `best_Ey`, `thetas`). An exception after at least one evaluation ends the block and returns the last point; a failing first evaluation is re-raised. Start: 1 V everywhere or the stored best (by `frac` or `ovl` according to `FF_COST`). With `overlap` + annealing: four blocks of `OPT_MAXEVAL // 4`.

Launchers: `_ff_frac.sh`, `_ff_ovl.sh`, `_ff_ovl3.sh`, `_ff_ovl3_soft.sh`, `_ff_t10_soft.sh`, `_ff_t20_soft.sh` ([launchers](launchers.md)).

## Recorded results

| run | settings | result (`data/twoelectrode/<run>/opt_history.npz`) | note (BO Chat Notes) |
|---|---|---|---|
| `ff_frac` | fraction, σ 3° | best frac 0.9405 (from 0.9278 at flat 1 V) | near-uniform V is almost optimal for collimation |
| `ff_ovl` | overlap, annealed 12→3° | — | negative result: the anneal ended in a structured basin; frac 0.49 at the σ = 3° endpoint |
| `ff_ovl3` | overlap, fixed 3°, free walls | ovl 5.456, frac 0.611 | |
| `ff_ovl3_soft` | overlap, fixed 3°, soft W = 11.1, VMAX 7 | ovl 5.427, frac 0.926 | anchored wins 1.58× in in-lobe power (0.994 vs 0.631 of the target lobe) with a single clean lobe |
| `ff_t10_soft`, `ff_t20_soft` | steering to 10°, 20° | 3 and 14 evaluations stored, frac ≤ 0.017 | stopped early; no result recorded in the notes |

![Free vs soft-anchored walls, overlap cost at σ = 3°](img/ff_anchoring_AB.png)

*`data/twoelectrode/ff_anchoring_AB.png`: overlap per evaluation (left), best far fields (middle), best control voltages (right).*
