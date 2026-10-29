# `opt_2electrode/run_2electrode_focus_sym.py`

!!! warning "Legacy campaign"
    See [the common structure and legacy note](run_2electrode_focus.md#common-structure-of-the-run_2electrode_-scripts).

A variant of [`run_2electrode_focus.py`](run_2electrode_focus.md) with **free** LC walls (as the base) but

1. a **Gaussian** target, `frac = Σ I·G / Σ I`, $G = e^{-y^2/2\sigma^2}$, `TARGET_SIGMA = 1.5` µm;
2. **mirror-symmetric** voltages: BOBYQA over 6 half-coefficients, mirrored to 12 (same `_mirror` / `cost_sym` / `main` as [`run_2electrode_focus_anchored.py`](run_2electrode_focus_anchored.md#_mirror)).

`BASE = .../data/twoelectrode/focus12_sym`. `OPT_MAXEVAL` default 120.

## Functions

`_anderson_scl`, `lc_from_coeffs`, `forward`, `cost` (Gaussian `frac`), `_mirror`, `cost_sym`, `main`: see the two pages linked above.

## Recorded result

`data/twoelectrode/focus12_sym/opt_history.npz`: 7 stored evaluations, best frac 0.180.
