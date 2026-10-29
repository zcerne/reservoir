# `plotting/plot_function_n4_harmonics_distortion.py`

Figure for the result of `characterization/n4_harmonics_distortion.py` (`harmonic_specter()`), Method D: harmonic and intermodulation distortion of a two-tone phase sweep. It shows **where the nonlinear power sits**. Called by [`PlotMain`](plot_main.md) for `n4_field` and `n4_intensity`, with the harmonics dataset passed as `data` when it exists. No command line.

See [n4_harmonics_distortion](../characterization/n4_harmonics_distortion.md#harmonic_specter) for the method and [theory](../../theory/characterization.md#n4-harmonic-and-intermodulation-distortion).

![n4 figure](img/n4_harmonics_distortion_05_a10_field.png)

*Example output: `n4_harmonics_distortion_a10_n4_field.png` of `data/final_reservoir_comparison/05_adding_mirror` (2026-08-03).*

## Module constants

| name | value |
|---|---|
| `KIND_COLOR` | `{"dc": "gray", "fundamental": "C0", "harmonic": "C1", "intermod": "C2", "other": "C3"}`; shared by the spectrum and the power-by-kind bars |

## Functions

### `plot_n4_harmonics_distortion`

```python
plot_n4_harmonics_distortion(res: dict, fig_dir: str | Path, suffix: str = "",
                             data: dict | None = None,
                             normalize: bool = True) -> Path
```

| name | type | default | meaning |
|---|---|---|---|
| `res` | `dict` | **required** | n4 result dict |
| `fig_dir` | `str | Path` | **required** | output directory (created) |
| `suffix` | `str` | `""` | appended to the file name |
| `data` | `dict | None` | `None` | the harmonics dataset; if given, adds a panel of \|output\|² over the sweep |
| `normalize` | `bool` | `True` | express every power in % of the fundamental power |

Layout:

| panel | shown when | content |
|---|---|---|
| spectrum (top, full width) | `res` has a non-empty `spec_nu` | bar per sweep-frequency bin ν, coloured by class (`spec_kind`), labelled with `spec_label` (f1, 2f1, f2−f1, …); log y |
| power by kind | always | dc / fundamental / harmonic / intermod / other; log y; labelled in % when normalized |
| power by order | always | `power_by_order`; log y; labelled in % when normalized |
| \|output\|² over the sweep | `data` given | `imshow` of \|outputs\|² (sweep phase × output feature), `magma` |

Results without `spec_nu` (older dicts) still plot, with the bottom row only.

Keys read from `res`: `power_by_kind`, `power_by_order`, `max_order`, `tones`, `thd`, `imd`, `distortion_frac`, `linear`, and for the spectrum `spec_nu`, `spec_power`, `spec_kind`, `spec_label`.
Keys read from `data`: `outputs`, optional `t` (sweep phase; else the sample index).

Axis rules:

- **Normalized** (`normalize=True` and a positive fundamental): powers are divided by `P_fund / 100`, all log axes are pinned to `[1e-7, 3000]` %, and zero-power classes sit on the 1e-7 floor and are labelled `0`. Figures of different runs are then comparable by eye.
- **Not normalized:** the spectrum floor is `1e-10 · max`, and zero bars sit at 0.1 × the smallest positive value.
- The spectrum x range ends 2 bins after the last bin above `1e-9 · max` (the analysis' numerical zero).

**Returns and writes** `<fig_dir>/n4_harmonics_distortion<suffix>.png` (140 dpi). The super-title gives tones, THD, IMD and distortion fraction in %.

!!! note "Reading the figure"
    The function docstring: an \|E\|² readout manufactures the order-2 set on its own, from a perfectly linear field, while only higher orders prove nonlinearity of the device. That is why the spectrum panel, which shows *which* products exist, is the main panel.
