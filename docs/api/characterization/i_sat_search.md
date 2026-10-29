# `i_sat_search`

`characterization/i_sat_search.py` — finds the **stationary operating point**
of the CW space reservoir (Nd:YAG saturable gain, 4 input strips).

**Purpose.** The FDTD reaches only ~33 ps, while the stationary state is the
µs balance of pump refill and stimulated burn of the inversion. The optical
field equilibrates 10⁵–10⁸× faster than the inversion moves, so the stationary
state is the self-consistent pair $(N_3^*, I^*)$:

$$I^* = \text{steady field for a frozen } N_3^*,\qquad N_3^* = \frac{N_{3,0}}{1+I^*/I_\text{sat}}.$$

The script finds it by damped fixed-point iteration (adiabatic elimination of
the fast field), sweeps the per-strip drive $s=I_\text{in}/I_\text{sat}$ and
reports the drive where the mean inversion depletion is closest to 0.5 (the
graded, partially saturated regime). Units are dimensionless: intensities in
units of $I_\text{sat}$, so $I_\text{sat}=1$ and $N_{3,0}=1$.

**Field backend.** A self-contained paraxial split-step beam-propagation model
(transverse diffraction + longitudinal saturable gain). The docstring describes
an FDTD backend (`steady_field_fdtd`, `--backend fdtd`) as a hook; **neither the
function nor the flag exists** in the code. The vault note records why: GPUmeep
lacks a per-cell inversion initialisation, a population freeze and a 2D
in-crystal intensity readout.

## Command line

```bash
python characterization/i_sat_search.py --design data/signal_modulation/design04_4source
python characterization/i_sat_search.py --design ... --drive 1.0 --plot out.png
```

| flag | type | default | meaning |
|---|---|---|---|
| `--design` | str | required | design folder with `simulation_data.json` |
| `--drive` | float | `None` | single per-strip drive in units of $I_\text{sat}$; omitted → 13-point ladder `logspace(-1.5, 1.5, 13)` |
| `--g0L` | float | `2.32` | small-signal gain–length product (the design $gL$) |
| `--Nx` | int | `240` | grid points along propagation |
| `--Ny` | int | `176` | transverse grid points |
| `--plot` | str | `None` | save a 3-panel figure (depletion vs drive, output profile at the operating point, stationary $N_3/N_{3,0}$ map) |
| `--verbose` | flag | off | print every iteration |

**Inputs.** From `simulation_data.json`: `crystal.sizes` → $(L_x, L_y)$;
every `source_*` dict with `component == "Ey"` → a strip at
`position.y` (default 0) with width `position.size[1]`; refractive index
`crystal.n`, else `background_index`, else 1.82. The wavelength is fixed at
1.064 µm (not a flag).

**Outputs.** Printed per drive: mean depletion $1-\langle N_3\rangle/N_{3,0}$,
`OK`/`NOCONV` with iteration count, peak output intensity; then the operating
point and a suggested ladder `s_op × (0.1, 0.25, 0.5, 1, 2, 4, 8)`. Optional
PNG. Nothing is written to the design.

**Runtime.** Pure numpy on a 240 × 176 grid; the vault records convergence in
about 12–19 iterations per drive (memory note `feedback_reservoir_memory_not_fdtd`).

## Functions

### `steady_field_bpm`

```python
steady_field_bpm(N3, cfg, drive, n_bg, lam, g0L) -> ndarray  # (Nx, Ny)
```

Steady $|A|^2$ for a frozen inversion map. Input field: the sum of the strips,
each $\sqrt{\text{drive}}$ inside $|y-y_c|\le w/2$. For each of `Nx` slices:
half diffraction step $\exp(-i k_y^2/(2k_0)\cdot dx/2)$ in Fourier space, gain
$A \leftarrow A\exp(\tfrac12 g_0 dx\,N_3/N_{3,0})$ with $g_0 dx = (g_0L/L_x)\,dx$,
second half step; store $|A|^2$.

| name | meaning |
|---|---|
| `N3` | `(Nx, Ny)` inversion map |
| `cfg` | dict from [`load_cfg`](#load_cfg) |
| `drive` | per-strip input intensity ($I_\text{sat}$ units) |
| `n_bg`, `lam` | background index, wavelength in µm ($k_0=2\pi n/\lambda$) |
| `g0L` | small-signal gain–length |

### `stationary_state`

```python
stationary_state(cfg, drive, n_bg=1.82, lam=1.064, g0L=2.32,
                 max_iter=60, tol=1e-4, damp=0.5, verbose=False) -> (N3, I_map, iters, converged)
```

Start from full inversion; repeat: `I = steady_field_bpm(N3)`,
`N3_new = N3_0/(1 + I)`, `rel = max|N3_new − N3|/N3_0`,
`N3 ← (1 − damp)·N3 + damp·N3_new`; stop when `rel < tol`. Returns the
damped `N3`, the last intensity map, the iteration count and a convergence flag
(`False` after `max_iter`). The loop is negative feedback (more $I$ → less
$N_3$ → less gain), so it converges; the damping is a safety margin.

### `load_cfg`

```python
load_cfg(design_dir, Nx=240, Ny=176) -> dict
```

Returns `{"Lx", "Ly", "Nx", "Ny", "N3_0": 1.0, "strips": [(y_c, w), ...], "n_bg"}`
from the design JSON as described above.

### `main`

```python
main() -> None
```

CLI entry point (above). `drive` is **per strip** (label corrected in commit
`a231b53`): where the beams overlap in the gain the local sum is higher, which
is why mean depletion 0.5 is reached at a per-strip drive above $I_\text{sat}$.

## Recorded results

`design04_4source`: operating point at per-strip drive ≈ 1.8 $I_\text{sat}$;
suggested ladder 0.18 / 0.45 / 0.89 / 1.78 / 3.56 / 7.1 / 14.2 $I_\text{sat}$
(`RC - Chat Notes`, 2026-09-09; memory note `feedback_reservoir_memory_not_fdtd`).
The $\tau$-based $I_\text{sat}=h\nu/(\sigma\tau)=2.9$ kW/cm² corresponds to about
amp 0.035 per strip in the simulation units.

!!! warning "Limits"
    - BPM, not FDTD: no reflections, no vector effects, scalar paraxial propagation.
    - Absolute amplitudes need one calibration point (small-signal $gL$ or a known amp↔intensity run) to map back to simulation drive.
    - `g0L = 2.32` is the nominal design value. For narrow-line Nd:YAG gain the memory note `feedback_gpumeep_narrow_line_gain_shortfall` records measured single-pass gains of 1.35× (design01) and 1.166× (design03_realscale) instead of $e^{2.32}\approx10.2$.
