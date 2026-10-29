# `opt_2electrode/run_2electrode_discrete.py`

!!! warning "Legacy campaign"
    See [the common structure and legacy note](run_2electrode_focus.md#common-structure-of-the-run_2electrode_-scripts).

**Discrete electrode position, no splines.** The left wall carries one connected metal strip at $V_0$: a contiguous run of the 12 two-µm slots (start $s$, width $w$); the rest of the wall floats. Full ground plane on the right wall. The search is **exhaustive** over all 78 contiguous blocks ($\sum_{w=1}^{12}(12-w+1)$, including the 6 symmetric centred ones). Gaussian centre-focus target, $\sigma$ = 1.5 µm.

## Environment

| variable | default | meaning |
|---|---|---|
| `DESIGN` | `free` | `free`: free LC walls, $V_0$ = 3.0 V. `anchored`: $\varphi = \pi/2$ pinned on the y walls (`fwdbwd_relax`, 600 evaluations), $V_0$ = 1.5 V |
| `V0` | 3.0 (free) / 1.5 (anchored) | electrode voltage |
| `TAG` | `$DESIGN` | `BASE = .../data/twoelectrode/discrete_<TAG>` |

The docstring derives the anchored $V_0$: anchoring spans `SPAN` = 24 µm and the field acts over `GAP` = 12 µm, so the Fréedericksz threshold is $V_\text{th} = \text{GAP}\,(\pi/\text{SPAN})\sqrt{K_1/(\varepsilon_0\Delta\varepsilon)} = 0.557$ V; $V_0 = 1.5$ V = 2.7 $V_\text{th}$.

Constants: `GAP, SPAN, NSEG = 12, 24, 12`; `electrode_width_um = SPAN/NSEG = 2`; `voltages_x_max = [0]*12` (ground); `TARGET_SIGMA = 1.5`.

## Functions

### `_anderson_scl`

```python
_anderson_scl(vxmin, phi0) -> (phi, theta)
```

`electrodes.set_voltages(x_min=vxmin, x_max=zeros(12))`, then the Anderson loop (`SCL_MAX = 12`). `NaN` entries in `vxmin` are floating (no Dirichlet condition).

### `evaluate`

```python
evaluate(bits) -> (frac, I, y)
```

`vx = where(bits > 0, V0, nan)`, relax, write `lc_fields.npz`, run GPUmeep, $I = |E_y|^2$ of `monitor_2`, Gaussian `frac`.

### `main`

Enumerates `configs = [(s, w) for w in 1..12 for s in 0..12-w]`. Unlike the other scripts it **does** reload the stored history: configurations already in `discrete_history.npz` are skipped. After each evaluation it saves `bits` (n, 12), `frac` (n,), `best_I`, `y` to `<BASE>/discrete_history.npz`. Prints the best strip and whether it is symmetric.

## Recorded results

From `data/twoelectrode/discrete_*/discrete_history.npz` (all 78 configurations each):

| run | best frac |
|---|---|
| `discrete_free` | 0.2146 |
| `discrete_anchored` | 0.1646 |
| `discrete_anchored_sat` | 0.1717 |

`discrete_anchored_sat` has no launcher in the repo; it presumably used `DESIGN=anchored` with a higher `V0` (inference from the name).
