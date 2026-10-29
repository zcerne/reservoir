# `plotting/plot_twotone_spectrum.py`

Two-tone intermodulation spectrum: nonlinearity by the frequency method (`signal_modulation/design01b_twotone`). It reads the point sensor's **time trace** (`snap_point`), not the 1Ddft bins, and FFTs it with a Hann window. A rectangular window leaks −13 dB into the neighbouring bins and falls off as 1/f, which would bury a percent-level sideband a few resolution elements from a fundamental; the Hann window's first sidelobe is −31 dB and falls off as f⁻³.

Lines measured per drive:

| label | frequency | order |
|---|---|---|
| `f1`, `f2` | 1/λ₁, 1/λ₂ (`source_1.lam`, `source_2.lam`) | 1 |
| `2f1-f2`, `2f2-f1` | | 3 |
| `3f1-2f2`, `3f2-2f1` | | 5 |

IMD3 = (third-order power) / (fundamental power), IMD5 likewise. A linear medium gives IMD3 at the numerical floor; a saturating one gives percent level or more.

## Command line

```text
python plotting/plot_twotone_spectrum.py <design_dir> <out.png> [peak ...]
```

| position | meaning |
|---|---|
| 1 `design_dir` | design folder |
| 2 `out.png` | figure path (directories created) |
| 3… `peak` | beat-peak amplitudes; each reads `snap_point_p<peak>.npz` (the slurm script's `--suffix p<peak>` convention). None: the unsuffixed `snap_point.npz` |

**Inputs:** `simulation_data.json` (`source_1.lam`, `source_2.lam`); `<design>/simulation_gpumeep/snap_point[_p<peak>].npz` (falls back to `<design>/simulation/` if `simulation_gpumeep/` does not exist) with `t` and `Ey`.

**Output:** `<out.png>` (140 dpi). One row per drive: the exit trace over three beat periods, and the Hann spectrum around the lines with dashed markers (green order 1, red order 3, orange order 5) and the IMD3/IMD5 values. With more than one drive, a bottom panel plots IMD3 and IMD5 against drive with drive⁴ (perturbative third order) and drive² references and the lowest-rung floor. A per-line table is printed.

```bash
# one drive, as in scripts/slurm_twotone_lips.sh (runs saved with --suffix p40)
python plotting/plot_twotone_spectrum.py data/signal_modulation/design01b_twotone \
    data/signal_modulation/design01b_twotone/figures/twotone_spectrum.png 40
```

Note that `out.png` is a path relative to the working directory, not to the design.

## Functions

### `spectrum`

```python
spectrum(suffix) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
```

`(f, P, t, E)`: Hann-windowed `rfft` power of the exit Ey trace, divided by `N · 0.5` (the window's coherent gain) before squaring. The point sensor stores `(N, 1)`; it is flattened first, because `(N, 1) * (N,)` broadcasts to an N × N matrix (6.4 GB at N = 80 000).

### `line_powers`

```python
line_powers(f, P) -> dict
```

`{label: (power, frequency, order)}`: power summed over `|f − ν| ≤ half`, with `half = max(2 · Δf_bin, 0.25 · |f2 − f1|)`.

## Notes

- The IMD ratio is plotted against drive⁴, not drive²: a third-order sideband's amplitude goes as E³, so its power as E⁶, and the ratio to the fundamentals' E² power as E⁴ (commit `4ccc92c`).
- The comment on `half` says "never wider than half the spacing", but `max` makes it **at least** a quarter of the spacing and at least two bins. With a coarse frequency resolution (short record) the windows of neighbouring lines can overlap. See [known issues](../../known-issues-plotting.md).
- `axes` is created with `2 if not extra else 2` columns; the conditional has no effect.
