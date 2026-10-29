# `opt_2electrode/run_2electrode_focus_anchored.py`

!!! warning "Legacy campaign"
    See [the common structure and legacy note](run_2electrode_focus.md#common-structure-of-the-run_2electrode_-scripts).

A variant of [`run_2electrode_focus.py`](run_2electrode_focus.md) with three changes:

1. **Anchored LC walls.** `lc_mode: "fwdbwd_relax"`, `lc_relax_maxeval: 600`, `face_phi: [None, None, π/2, π/2, None, None]` (hard planar pinning $\varphi = \pi/2$ on the y walls).
2. **Gaussian target.** `frac = Σ I·G / Σ I` with $G = e^{-y^2/2\sigma^2}$, `TARGET_SIGMA = 1.5` µm.
3. **Mirror-symmetric voltages.** BOBYQA runs over `NCTRL // 2 = 6` half-coefficients; [`_mirror`](#_mirror) builds the full 12 by reflection. Start `1.5` V. No scipy fallback.

`BASE = .../data/twoelectrode/focus12_anchored`. `OPT_MAXEVAL` default 120. The docstring is copied from the base script and still says "free LC BCs" and "cost = 1 − P_center/P_tot".

## Functions

`_anderson_scl`, `lc_from_coeffs`, `forward`, `cost`: as in [`run_2electrode_focus.py`](run_2electrode_focus.md#functions), with the Gaussian `frac`.

### `_mirror`

```python
_mirror(half) -> np.ndarray
```

`concat([half, half[::-1]])`.

### `cost_sym`

```python
cost_sym(half, grad=None) -> float
```

`cost(_mirror(half))`.

### `main`

BOBYQA over `n = 6` in `[0, VMAX]`; resume takes `coeffs[best][:6]` from the stored history.

## Recorded result

`data/twoelectrode/focus12_anchored/opt_history.npz`: 13 stored evaluations, best frac 0.164 (subject to the [history-overwrite caveat](run_2electrode_focus.md#common-structure-of-the-run_2electrode_-scripts)). BO Chat Notes list "anchored ≤ 0.172" for the anchored variants.
