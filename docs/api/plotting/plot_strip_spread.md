# `plotting/plot_strip_spread.py`

How a single strip source spreads through the guide and crystal of a `signal_modulation` strips design (`design01d_strips`: 1 µm strip at ±1.25 µm; `design03b_strips`: 5.48 µm at ±6.85 µm, per the code comment).

- **Top:** full-cell steady-state \|Ey\| at the readout line from the `field_map` 2Ddft monitor, with the crystal (white dashed) and the two 1 µm guides (grey) outlined and the source strip marked in lime. The colour scale is clipped at the 99th percentile, because the monitor includes the source plane, whose singular column would otherwise own vmax.
- **Bottom:** \|Ey\| cross-sections at five x stations (just inside the entry, −w/4, 0, +w/4, just inside the exit), each normalised to its own maximum, with the source strip shaded and the other strip's centre dotted.

It then prints, per station, the intensity on the other strip's footprint over that on its own footprint (the overlap the vault notes quote as 0.002 → 0.575 → 0.175).

## Command line

```text
python plotting/plot_strip_spread.py <design_dir> <out.png> [suffix]
```

| position | default | meaning |
|---|---|---|
| 1 `design_dir` | **required** | design folder |
| 2 `out.png` | **required** | figure path |
| 3 `suffix` | `""` | run suffix; reads `field_map_<suffix>.npz` |

**Inputs:** `<design>/simulation_gpumeep/field_map[_<suffix>].npz` (`Ey`, `(Nx, Ny)` or `(n_freq, Nx, Ny)`; the first frequency is used); `simulation_data.json` keys `field_map.position.size`, `crystal.sizes`, `source_1.position` (`y`, `size`), optional `source_2.position.y` (else the mirror of `source_1`).

**Output:** `<out.png>` (140 dpi).

```bash
python plotting/plot_strip_spread.py data/signal_modulation/design01d_strips \
    data/signal_modulation/design01d_strips/figures/strip_spread.png
```

`scripts/slurm_sigmod03b_spread_lips.sh` calls it after each run as `plotting/plot_strip_spread.py "$DESIGN" "$DESIGN/figures/strip_spread_a${AMP}.png" "$TAG"`, and treats a plotting failure as non-fatal.

## Notes

- The x and y axes are `linspace(−size/2, size/2)` of the monitor: the monitor is assumed to be centred on the origin.
- The guides are drawn as 1 µm long boxes at the crystal ends, and the source is drawn at x = −w/2 − 1; neither is read from the JSON.
- Only `simulation_gpumeep/` is searched.
- The colour-bar label says "at 1.064 um" as fixed text.
