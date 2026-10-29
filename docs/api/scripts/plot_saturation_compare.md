# `plot_saturation_compare`

`scripts/plot_saturation_compare.py` — saturation curves of 04 (LC) vs 03b
(isotropic) from their `amp_sweep.npz`, Ey only. The docstring's conclusion:
the two designs saturate almost identically, so the nonlinearity comes from the
dye gain rather than the liquid crystal.

- Left: normalized response $g_\ell=\lVert\,\lvert y_\ell\rvert\,\rVert/\sqrt{n_\ell}/L_\ell$
  divided by $g$ at the first level (labelled "rel. to level 1"), log drive axis,
  dashed line at the design operating point amp 10.
- Right: best-linear-map drift (method C,
  [`amplitude_dependance`](../characterization/n3_amplitude_dependant.md#amplitude_dependance)).

## Command line

```bash
python scripts/plot_saturation_compare.py
```

No flags. **Inputs:** `data/lasing_testing/{04_adding_LC,03b_isotropic_ds}/datasets/amp_sweep.npz`
(needs `components`, `levels`, `level_id`; a missing file is skipped with a
message). **Output:** `data/lasing_testing/04_adding_LC/figures/saturation_04_vs_03b.png`
and a printed line per design: $g$ at the first level and the relative curve.

!!! note
    The normalization divides by the **first** level's value; the labels assume
    the first level is 1, as in the overnight sweeps (`--levels 1,10,30,…`). A
    missing level gives `nan`; if the first level is missing the whole curve is `nan`.
