# `plotting/plot_ipc_drive_comparison.py`

Drive 50 against drive 100 IPC for the 05 isotropic cavity and the 05b LC-patch cavity. The Dambre spectra are **recomputed** from the raw `ipc_4src_a*.npz` instead of read from the n6 stats cache, so both designs go through the same pipeline. The module docstring records why: an earlier mix of `max_degree` 5 and 3 runs made the 05 numbers irreproducible (25.60 field total against 23.29 from a fresh `max_degree=4` recompute).

## Command line

```text
python plotting/plot_ipc_drive_comparison.py [--figdir FIGDIR] [--max-degree MAX_DEGREE]
```

| flag | default | meaning |
|---|---|---|
| `--figdir` | `<repo>/data/reservoir_types/res_iso_gain/05/figures` | output directory |
| `--max-degree` | `5` | highest total polynomial degree of the IPC targets |

**Inputs** (fixed in `DESIGNS`, relative to the repository):

| design | file |
|---|---|
| `05 isotropic` | `data/reservoir_types/res_iso_gain/05/datasets/ipc_4src_a{50,100}.npz` |
| `05b LC patch` | `data/reservoir_types/res_lc_gain/05b/datasets/ipc_4src_a{50,100}.npz` |

If any of the 8 (design, drive, readout) combinations is missing, the script prints the list and writes **no** figure.

**Outputs** in `--figdir`:

| file | content |
|---|---|
| `ipc_50_vs_100.png` | design 05: field and intensity degree spectra (grouped bars, drive 50 next to 100, with total and d≥2 changes in %), plus the per-degree change 50 → 100 |
| `ipc_05_vs_05b_50_vs_100.png` | 2×2 small multiples, both designs × both readouts |
| `ipc_linear_vs_nonlinear_50_vs_100.png` | dumbbell chart: nonlinear capacity (d ≥ 2) for all four rows, and linear capacity d1 for the field rows only |

```bash
python plotting/plot_ipc_drive_comparison.py
python plotting/plot_ipc_drive_comparison.py --max-degree 5 --figdir <dir>
```

## Module constants

| name | value |
|---|---|
| `REPO`, `TYPES` | repository root, `REPO/data/reservoir_types` |
| `DEFAULT_FIGDIR` | `TYPES/res_iso_gain/05/figures` |
| `DESIGNS` | list of `(label, path template)`, see above |
| `DRIVES` | `(50, 100)` |
| `MODES` | `("field", "intensity")` |
| `C50`, `C100` | `"#3b6fd4"` (blue), `"#e07b39"` (orange); fixed order, never cycled. The comment records CVD checks; because orange is below 3:1 contrast on white, every bar carries a value label |
| `INK`, `MUTED`, `GRID`, `RULE` | text and line greys |

## Functions

### `spectra`

```python
spectra(max_degree: int, degs: list[int]) -> dict
```

`{(design, drive, mode): {"by", "total", "nl", "d1", "M", "ch", "rank"}}` for every available combination: `by` is the capacity list over `degs`, `nl` the sum over degrees ≥ 2, `M` the probe count, `ch` the number of PCA channels kept, `rank` the numerical rank. Uses the local `_reduce_state` and `n6.dambre_ipc(..., max_features=Xr.shape[1])`.

### `fig_design_05`

```python
fig_design_05(S, figdir, degs, max_degree) -> Path
```

Writes `ipc_50_vs_100.png` (three panels, 14 × 4.6 in). The third panel shows `by[100] − by[50]` for every degree where either drive reaches 0.01.

### `fig_cross_design`

```python
fig_cross_design(S, figdir, degs, max_degree) -> Path
```

Writes `ipc_05_vs_05b_50_vs_100.png`. The intensity panels print "d1 parity-suppressed in \|E\|²" instead of a d1 change, because the intensity d1 is noise-floor residue. A footer notes that cross-design totals are **not** probe-matched (each design's probe count sets the PCA channel cap).

### `fig_linear_vs_nonlinear`

```python
fig_linear_vs_nonlinear(S, figdir) -> Path
```

Writes `ipc_linear_vs_nonlinear_50_vs_100.png`. The d1 panel is field-only on purpose (same parity reason).

### `main`

```python
main() -> None
```

Parses the command line, computes `spectra`, stops if anything is missing, writes the three figures.

## Internal helpers

| helper | what it does |
|---|---|
| `_reduce_state(X)` | same reduction as [`plot_ipc_by_drive._reduce_state`](plot_ipc_by_drive.md#internal-helpers) but returns `(scores, k, rank)` (or `(Xf, F, F)` when no reduction is needed); does not print |
| `_style(ax, axis="y")` | light grid on one axis, top/right spines hidden, muted ticks |
| `_grouped(ax, v50, v100, degs)` | grouped bars, value labels above 0.005, y limit 1.22 × max |
| `_delta_note(a, b, key)` | `"a → b  (+x.x%)"` |
| `_save(fig, out)` | 140 dpi, white background, prints the path |

## Gotchas

- The suptitles state conclusions as fixed text ("Drive 50 beats drive 100 in both cavities…", "Over-driving saturates the nonlinear channels…", "both MEEP"). They do not change with the data; check them against the bars after any recompute.
- Inputs are read only from the local repository tree; there is no mirror fallback. The Nextcloud checkout normally has no datasets.
