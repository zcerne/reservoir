# `opt_2electrode/run_2electrode_fingers.py`

!!! warning "Legacy campaign"
    See [the common structure and legacy note](run_2electrode_focus.md#common-structure-of-the-run_2electrode_-scripts).

**IPS/FFS finger comb.** Eight identical fingers (1.5 µm wide, 3 µm pitch) on the left wall, a full ground plane on the right wall, free LC walls. The 8 per-finger voltages in `[-VMAX, +VMAX]` are the degrees of freedom: differences between adjacent fingers make the field arc (angle encoding), the mean sets the through-field bias. Gaussian centre-focus target ($\sigma$ = 1.5 µm), BOBYQA with resume.

| constant | value |
|---|---|
| `GAP, SPAN, NFING` | 12, 24, 8 |
| `VMAX` | 3.5 V |
| `TARGET_SIGMA` | 1.5 µm |
| `BASE` | `.../data/twoelectrode/fingers8` |
| electrodes | `electrode_width_um: 1.5`, `electrode_widths: {"x_max": SPAN/NFING}` (ground: full coverage) |

## Functions

### `_anderson_scl`

```python
_anderson_scl(vxmin, phi0) -> (phi, theta)
```

`set_voltages(x_min=vxmin, x_max=zeros(8))`, Anderson loop (`SCL_MAX = 12`).

### `evaluate`

```python
evaluate(volts) -> (frac, I, y)
```

Relax, write `lc_fields.npz`, GPUmeep forward, Gaussian `frac` of $|E_y|^2$.

### `main`

BOBYQA over 8 voltages in `[-3.5, 3.5]`. Start: the alternating comb $2(-1)^k$ V (the IPS baseline), or the stored best. Saves `volts`, `frac`, `best_I`, `y` to `opt_history.npz`. `OPT_MAXEVAL` default **150**.

Launcher: [`_fingers8.sh`](launchers.md).

## Recorded result

Best frac **0.2252** (150 evaluations, `data/twoelectrode/fingers8/opt_history.npz`). The optimum was alternating ±2 V with one detuned finger (+0.93 V); the pure comb gave 0.141 (BO Chat Notes, 2026-07-13/14).
