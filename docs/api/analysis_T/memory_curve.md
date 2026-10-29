# `analysis_T/memory_curve.py`

The **linear memory curve** $m(d)$ from the symbol-drive runs (`mem_*` designs). For each condition it pools per-symbol feature vectors across seeds, ridge-regresses them against the input symbol $d$ steps back, and reports $m(d)$ = squared correlation on a held-out split. The memory capacity is $\text{MC} = \sum_{d\ge1} m(d)$ (the present input $d=0$ excluded).

The input sequence is rebuilt with [`symbols_source.symbol_sequence`](../root/symbols_source.md#symbol_sequence) from the design's seed and `n_sym = ceil(end_time/symbol_length) + 1`; nothing about $u(n)$ is stored on disk.

## CLI

| flag | default | meaning |
|---|---|---|
| `--base` | `data/memory_testing` | folder holding the `mem_*` designs; outputs go here too |
| `--taps` | `8` | sub-window means per symbol window |
| `--washout` | `--max-delay` | symbol windows dropped at the start of each run; raised to `--max-delay` if smaller (with a note), so every $u[n-d]$ exists |
| `--max-delay` | `8` | largest $d$ |
| `--ridge` | `1e-3` | ridge parameter |
| `--out` | `memory_curve` | basename of `<out>.json` / `<out>.png` in `--base` |

```bash
python analysis_T/memory_curve.py --base data/memory_testing --out memory_curve
```

Conditions (module constant `CONDITIONS`, label → glob in `--base`):

| label | glob |
|---|---|
| `cavity p150` | `mem_R0.5_p150_s*` |
| `cavity p0` | `mem_R0.5_p0_s*` |
| `mirrorless p150` | `mem_Rnone_p150_s*` |

## Functions

### `envelope`

```python
envelope(ey, dt, periods=2.0, lam=0.55) -> ndarray
```

$E_y^2$ smoothed over `periods` optical periods (period = `lam` time units).

### `run_features`

```python
run_features(folder, taps, washout) -> (features, window_idx, u)
```

Reads the symbols source of the design (the first object with `source_type == "symbols"`), the run's `simulation_meep/point_snap.npz` (`t`, `Ey[:, 0]`), and cuts the envelope into windows $[nT, (n+1)T)$ for $n$ = `washout` … $\lfloor t_\text{end}/T\rfloor - 1$ (`main` passes $\max(\text{washout}, \text{max-delay})$). Feature per window: `[mean, mean of each of taps sub-windows]` (windows with fewer than `taps` samples are skipped). Returns the features `(n_windows, taps+1)`, the window indices and the full symbol sequence.

### `ridge_m`

```python
ridge_m(X, y, alpha, train_frac=0.7, seed=0) -> float
```

Random 70/30 split (seeded), features standardised on the training part, intercept column, ridge solve $(X^\mathsf TX + \alpha I)w = X^\mathsf Ty$; returns the test $\text{corr}(p, y)^2$ (0 if either side is constant).

### `main`

For every condition and every folder with a `point_snap.npz`: features, then target `u[widx - d]` for $d = 0..\text{max\_delay}$; pools the runs; computes $m(d)$; prints `m(d)` and `MC(d>=1)`; writes `<base>/<out>.json` (label → list of $m(d)$) and `<base>/<out>.png`.

## Recorded result

`data/memory_testing/memory_curve.json`:

| condition | m(0) | m(1) | m(2) | MC(d ≥ 1) |
|---|---|---|---|---|
| cavity p150 | 0.002 | 0.015 | 0.047 | 0.55 |
| cavity p0 | 0.138 | 0.449 | 0.135 | 0.86 |
| mirrorless p150 | 0.998 | 0.997 | 0.883 | 2.37 |

These values are not discussed in the vault notes. Two features of the code limit how far they can be read (both unverified as causes):

!!! warning "Window alignment (and the index wrap-around fixed in `c0c1e7f`)"
    - Windows are cut at $[nT, (n+1)T)$ with no allowance for the propagation delay from source to `point_snap`, so the output recorded in window $n$ can straddle symbols $n-1$ and $n$, and the sub-window taps can read both. The mirrorless (single-pass) run scoring $m(0) \approx m(1) \approx 1$ and $m(2) = 0.88$ is consistent with such a transit-delay effect rather than with stored memory (inference).
    - Until commit `c0c1e7f`, `u[widx - d]` with `widx` starting at `washout = 3` and `d` up to 8 gave **negative indices**, which NumPy wrapped to the end of the sequence: for $d > 3$ the first windows of each run were paired with symbols from the end of the run. The recorded `memory_curve.json` above predates the fix and has not been recomputed.
    - The envelope is smoothed over ~2 optical periods with `mode="same"`, so the first and last taps of a window also see the neighbouring symbols. A noise-free synthetic check (output window $n$ carrying $u[n-1]$ only) gave $m(0) = 0.97$, $m(1) = 1.00$, $m(2) = 0.98$, $m(d \ge 3) \le 0.22$: the taps alone make $m(d \pm 1)$ readable.

Background: the real Nd:YAG memory (230 µs inversion relaxation) cannot be simulated in FDTD; these `mem_*` designs instead probe the round-trip memory of a pre-inverted dye cavity at the optical timescale (one symbol = one round trip = 95 t.u., per `symbols_source.py`). See [Theory → memory](../../theory/reservoir-computing.md#memory-from-the-population-inversion).
