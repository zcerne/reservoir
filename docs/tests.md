# Tests and diagnostics

The Reservoir repository has **no automated test suite** for the analysis code:
no `tests/` folder, no `conftest.py`, and no `test_*` functions in
`characterization/`, `scripts/` or `diagnostics/`. What serves as tests are
standalone scripts of four kinds, listed on this page:

1. **Synthetic sanity checks** with a known answer (root `svd_test.py`, `lsqv_test.py`).
2. **Built-in self-checks and thresholds** of the characterization code, plus a synthetic recipe to exercise it.
3. **Environment and physics validation runs** in the cluster scripts.
4. **Diagnostics** (`diagnostics/`): one-off GPUmeep-vs-MEEP parity probes from July 2026.

Nothing on this page was re-run to write it; every recorded number names its
source. "Expected" outcomes are derived from the definitions and say so.

## Summary

| file | kind | checks | runs today? | recorded result |
|---|---|---|---|---|
| [`svd_test.py`](#svd_testpy) | synthetic | SVD rank reveals a product feature; linear R² per mode; XOR needs the product | yes (numpy, matplotlib not needed) | none recorded |
| [`lsqv_test.py`](#lsqv_testpy) | synthetic | `lstsq` line fit, plotted | yes (needs a display for `plt.show()`) | none recorded |
| [synthetic recipe](#synthetic-check-of-the-characterization-modules) | synthetic | n2, n5, n6, n7 on linear $G$ vs $\lvert Gu\rvert^2$ | yes (numpy only) | expected values derived |
| [`compare_director_vs_qtensor.py`](api/characterization/compare_director_vs_qtensor.md) | self-check | BLA recovers a known $G$; director vs Q equivalence | needs the T-matrices | corr 0.131, both $1-R^2$ 6e-31 |
| [`lips_build_pmp_env.sh`](api/scripts/slurm-lips.md#lips_build_pmp_envsh) | environment | MPI MEEP really parallel (`mpirun -np 4` → 4 ranks) | on lips F5 | — |
| [`lips_add_pkg.sh`](api/scripts/slurm-lips.md#lips_add_pkgsh) | environment | the whole stack imports | on lips F5 | — |
| [`slurm_cross_cpu_lips.sh`](api/scripts/slurm-lips.md#slurm_cross_cpu_lipssh) | physics | gpumeep vs MEEP on the same cross-saturation ladder | on lips | gpumeep/MEEP 0.3 % RMS on 05d (`RC - Project history`) |
| [`slurm_sigmod03_lips.sh`](api/scripts/slurm-lips.md#slurm_sigmod03_lipssh) | physics | small-signal gain $e^{2.32}\approx10.2\times$ at amp 3 | on lips | measured gain 1.166× instead of 10.2× (design01: 1.35×; memory note `feedback_gpumeep_narrow_line_gain_shortfall`) |
| [`slurm_sigmod03b_spread_lips.sh`](api/scripts/slurm-lips.md#slurm_sigmod03b_spread_lipssh) | physics | strip-overlap ratios reproduce design01d's 0.002 / 0.150 / 0.575 / 0.478 / 0.175 | on lips | — |
| worst-case rung in `slurm_ipc_05d_*.sh` | physics | populations stay positive at all-strips-max drive | on lips | 110 all-strips clean (job 29782666) |
| [`diagnostics/*`](#diagnostics) | parity probes | ε, director, geometry, source scale vs MEEP | 12 of 15 **no** (deleted dependencies) | `diag_eps*.npz` committed |

## Synthetic checks (repository root)

### `svd_test.py`

"Does SVD reveal nonlinearity?" with a known ground truth. (API page:
[`svd_test`](api/root/svd_test.md).) Two inputs
$x, y$ on a 100 × 100 grid over $[-1,1]^2$ (10 000 probes); the "medium"
computes $[x, y, xy]$, which is mixed into 20 detectors by a random Gaussian
matrix (seed 0) so the answer is not read off the column layout. The script

1. takes the SVD of the centred detector matrix, prints the singular values, the normalized values and the rank ($s/s_1>10^{-8}$);
2. for each mode, regresses its per-probe amplitude $U_{:,i}$ on $[1,x,y]$ (linear) and on $[1,x,y,xy,x^2,y^2]$ (quadratic) and tags modes with $R^2_\text{lin}<0.5\le R^2_\text{quad}$ as "nonlinear direction";
3. sums $R^2_\text{lin}$ over modes ("linear dimensions in the span") and reports `rank − linear dimensions` as the nonlinear dimension count;
4. XOR on the 4 corners: $R^2$ of the label $-\mathrm{sign}(xy)$ from $[1,x,y]$ and from $[1,x,y,xy]$.

The symmetric range matters: on $[-1,1]$ the product is orthogonal to $1, x, y$,
so it separates cleanly.

```bash
python svd_test.py
```

**Expected** (derived, not run): rank 3 (random 3 × 20 mixing is full rank);
quadratic $R^2=1$ for every mode; linear dimensions $=2.00$ (the span contains
$x$ and $y$ exactly, and $xy\perp\{1,x,y\}$ on the symmetric grid, so
$\sum_iR^2_\text{lin}=\mathrm{tr}(P_\text{lin}P_\text{span})=2$); nonlinear
dimensions $1.00$; XOR $R^2$ 0.000 without and 1.000 with the product column.
Individual modes are arbitrary rotations inside the span, so a single mode need
not be purely linear or quadratic. The helper `r2(target, A)` prints `w.shape`
on every call (leftover debug output).

### `lsqv_test.py`

Least-squares warm-up (API page: [`lsqv_test`](api/root/lsqv_test.md)): $y=3x+2+\epsilon$, $\epsilon\sim\mathcal U[0,1)$
(unseeded `np.random.rand`), 100 points on $[-2,2]$, fit `lstsq` on $[1,x]$,
plot data and fit with `plt.show()`. **Expected:** slope ≈ 3 and intercept ≈ 2.5
(the noise has mean 0.5). Nothing is asserted or saved.

```bash
python lsqv_test.py
```

## Synthetic check of the characterization modules

The vault states that the modules were "verified consistent on a linear-G +
$|E|^2$ stand-in: field = linear, $|E|^2$ = pure order-2"
(`RC - Code structure`), but no such script is committed. This snippet
reproduces the idea with numpy only:

```python
import sys, numpy as np
sys.path.insert(0, "characterization")
import n2_linear_residual as n2, n5_voltera_series as n5
import n6_dambre as n6, n7_dimention_expansion as n7

rng = np.random.default_rng(0)
K, F, M = 4, 40, 400
G = rng.normal(size=(F, K)) + 1j * rng.normal(size=(F, K))
U = rng.uniform(-1, 1, size=(M, K))          # Uniform[-1,1] i.i.d., as generate_ipc_data
field = U @ G.T
for name, Y in (("field", field), ("intensity", np.abs(field) ** 2)):
    d = {"inputs": U, "outputs": Y}
    print(name,
          "n2", n2.linear_residual(d)["residual_fraction"],
          "n5", n5.volterra_series(d)["nonlinear_fraction"],
          "n6", n6.dambre_ipc(d, max_degree=3)["ipc_by_degree"],
          "n7", n7.dimension_expansion(d)["plateau_r2"])
```

**Expected** (derived, not run): field — $1-R^2$ at round-off, Volterra
nonlinear fraction ≈ 0, IPC degree 1 ≈ 4 and degrees 2–3 zeroed by the floor
($2F_\text{eff}/M=0.4$), $R^2(K)\approx1$. Intensity — $1-R^2$ far from 0 (no
intercept, and no linear component at all), nonlinear fraction ≈ 1, IPC degree 2
≈ 10 (the $\binom{5}{3}=10$ products $u_iu_j$ and $\tilde P_2(u_i)$ that
$|Gu|^2$ spans) with degrees 1 and 3 ≈ 0, $R^2(K)\approx0$. This is the pattern
of the cached passive-LC results (`01_2D_director`: field linear, intensity IPC
degree 2 = 10.00).

## Built-in checks and thresholds

The characterization modules carry their own pass/fail thresholds; the verdict
strings in every `report()` come from them.

| module | verdict "linear" when |
|---|---|
| [`n1`](api/characterization/n1_superposition.md) | mean violation $<10^{-6}$ |
| [`n2`](api/characterization/n2_linear_residual.md) | mean $1-R^2<10^{-6}$; also flags `underdetermined` |
| [`n3`](api/characterization/n3_amplitude_dependant.md) | max drift $<10^{-6}$ |
| [`n4`](api/characterization/n4_harmonics_distortion.md) | nonlinear power $<$ `rel_thresh`·total |
| [`n5`](api/characterization/n5_voltera_series.md) | nonlinear fraction $<10^{-6}$ |
| [`n6`](api/characterization/n6_dambre.md) | degree ≥ 2 capacity $<10^{-6}$ |
| [`n7`](api/characterization/n7_dimention_expansion.md) | $R^2(K)>0.999$ |
| [`compare_director_vs_qtensor`](api/characterization/compare_director_vs_qtensor.md) | "SAME reservoir" if correlation > 0.98 and spectrum difference < 0.05 |

Further guards: `n2.linear_residual` and `n5.volterra_series` raise
`ValueError` for `test_frac <= 0`; `m1`, `n1`, `n2` raise on mismatched probe
counts; `Validator._reduce_state` truncates at the numerical rank. Parity
consistency (odd orders on the signal field, even in $|E|^2$ and Ez) is the
check that exposed the corrupted 2026-07-30 harmonics dataset (24 of 64 parts
written during a code rollout; `RC - Why only odd non-linearity`).

## Diagnostics

`diagnostics/` holds one-off probes written during the July 2026 GPUmeep-vs-MEEP
parity work on the "ladder" configurations (config 2: LC reservoir; config 4:
Bragg mirror). The ladder moved to the GPUmeep repository (commit `1bf5189`,
2026-07-15) and the root simulation classes were removed (commit `4d17990`,
2026-07-28), so **12 of the 15 scripts cannot run** on the current tree; the
two source-scale calibrations use only GPUmeep's `fdtd_2d` and MEEP, and `test.py`
only plots existing outputs.

| script | compares | config | status | output / recorded |
|---|---|---|---|---|
| [`calibrate_source_scale.py`](api/diagnostics/calibrate_source_scale.md) | plane `Ey` current-source amplitude, GPUmeep vs MEEP, vacuum | own | runs (needs `meep` + `jax`, e.g. smaug `pmp`) | printed ratio |
| [`calibrate_area_source.py`](api/diagnostics/calibrate_area_source.md) | 3 × 3 µm `Ez` area source, in-region $\lvert E_z\rvert$ | own | runs (same env) | printed correction |
| [`debug_eps.py`](api/diagnostics/debug_eps.md) | MEEP subpixel flag and max $\lvert E_y\rvert$, fresh rebuild | 2 | broken | — |
| [`debug_eps2.py`](api/diagnostics/debug_eps2.md) | same, cached LC | 2 | broken | — |
| [`debug_eps3.py`](api/diagnostics/debug_eps3.md) | MEEP subpixel ON vs OFF | 2 | broken | — |
| [`diag_director.py`](api/diagnostics/diag_director.md) | director interpolation, $\langle n_y^2\rangle$ | 2 | broken | — |
| [`diag_eps.py`](api/diagnostics/diag_eps.md) | $\varepsilon$ along the DBR axis | 4 | broken | `diag_eps.npz`: $\langle\varepsilon_{yy}\rangle$ 3.244 (MEEP) vs 3.427, $\langle1/\varepsilon_{yy}\rangle$ 0.3553 vs 0.3508 |
| [`diag_eps2.py`](api/diagnostics/diag_eps2.md) | $\varepsilon_{yy}$ at identical Yee points, mirror 1 | 4 | broken | `diag_eps2.npz`: 2.877 vs 3.093 (×1.075), RMS 0.43 |
| [`diag_epsinv.py`](api/diagnostics/diag_epsinv.md) | $\varepsilon_{yy}$ and $\varepsilon^{-1}_{yy}$ in the reservoir | 2 | broken (also a `range()` `TypeError`) | — |
| [`diag_geom.py`](api/diagnostics/diag_geom.md) | mirror layers and `monitor_2` position | 4 | broken | — |
| [`diag_lc_eps.py`](api/diagnostics/diag_lc_eps.md) | LC $\varepsilon_{yy}$ (inverse-of-inverse) | 2 | broken | — |
| [`diag_lc_eps2.py`](api/diagnostics/diag_lc_eps2.md) | LC forward $\varepsilon_{yy}$, $\varepsilon_{xy}$ | 2 | broken | — |
| [`diag_mirror_cells.py`](api/diagnostics/diag_mirror_cells.md) | Kottke mirror $\varepsilon_{yy}$ cell by cell | 4 | broken | — |
| [`diag_ybound.py`](api/diagnostics/diag_ybound.md) | reservoir y-edge $\varepsilon_{yy}$ | 2 | broken | — |
| [`test.py`](api/diagnostics/test.md) | plots of `01_basic_test` populations, snapshots, monitors | — | runs if the Orion mount is up | 5 PNGs |

The current GPUmeep-vs-MEEP validation lives in the GPUmeep repository's own
test suite (its "Test suite" page); the Reservoir-side cross-validation today is
the paired CPU/GPU cluster runs listed in the summary.
