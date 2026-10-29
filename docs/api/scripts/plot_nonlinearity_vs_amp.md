# `plot_nonlinearity_vs_amp`

`scripts/plot_nonlinearity_vs_amp.py` — nonlinearity vs drive amplitude, 04
(LC, anisotropic) vs 03b (isotropic control), from whatever
`harmonics*.npz` have assembled (can run mid-campaign).

- Left panel: odd-order (> 1) power relative to the fundamental — the honest
  measure of how nonlinear the **field** map is (an intensity readout would fake
  order 2). Points annotated with the percentage.
- Right panel: even-order power relative to the fundamental, floored at
  `FLOOR = 1e-12`. It should sit at the floor; even content would mean broken
  symmetry or an intensity leak.

## Command line

```bash
python scripts/plot_nonlinearity_vs_amp.py
```

No flags (module-level script). Designs are the constant `DES`
(`04_adding_LC`, `03b_isotropic_ds`). **Inputs:**
`data/lasing_testing/<design>/datasets/harmonics*.npz` (skipping names with
`analysis`), sliced to Ey via the `components` key; amplitude from `amps[0]`.
**Output:** `data/lasing_testing/04_adding_LC/figures/nonlinearity_vs_amp_04_vs_03b.png`
and one printed line per (design, amplitude): odd/fund, even/fund, THD.

## Functions

### `series`

```python
series(des) -> list[(amp, odd_over_fund, even_over_fund, thd)]
```

Runs [`harmonic_specter`](../characterization/n4_harmonics_distortion.md#harmonic_specter)
(defaults) on each Ey-sliced file of design `des`, sorted by amplitude. A zero
fundamental is replaced by 1e-300. Called twice (plot and print).
