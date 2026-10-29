# `functions_boundaries.py`

Generators of director **anchoring patterns** on the faces of a 2D or 3D LC cell: random, smoothed random, Perlin-like, sinusoidal, competing-tilt and topological-defect patterns. Each function returns per-face arrays of the azimuth $\varphi$ and polar angle $\theta$ of the anchored director $\mathbf n = (\sin\theta\cos\varphi,\ \sin\theta\sin\varphi,\ \cos\theta)$.

!!! note "Status on this branch"
    No module in this repository imports `functions_boundaries.py`. The LCrelax package ships its own `functions_boundaries.py`, which has a `patches_2d_boundaries` that this copy lacks; this copy has `perlin_2d_boundaries`, `smooth_random_2d_boundaries`, `defect_2d_boundaries` and `_perlin_1d`, which LCrelax's copy lacks. Which copy a SimpleSim design actually uses is decided inside LCrelax/SimpleSim, not here (inference: the LCrelax copy, since SimpleSim calls into LCrelax). This page documents the file as it is.

## Common conventions

| item | convention |
|---|---|
| `resolution` | grid points per µm |
| `dimensions` | `[sx, sy]` (2D) or `[sx, sy, sz]` (3D) in µm |
| points per axis | `n_x = int(sx·resolution) + 1`, likewise `n_y`, `n_z` |
| `ignore_faces` | 6 booleans `[x_min, x_max, y_min, y_max, z_min, z_max]`; `True` leaves that face free. 2D functions read only the first four. Default: all `False` |
| return value | `(face_phi, face_theta)`: two dicts keyed `"x_min"`, `"x_max"`, `"y_min"`, `"y_max"` (+ `"z_min"`, `"z_max"` in 3D). A value is a 1-D array, or `None` for a free face |
| array length | 2D: x-faces have `n_y` values, y-faces `n_x`. 3D: faces are raveled 2-D grids, x-faces `(n_y, n_z)`, y-faces `(n_x, n_z)`, z-faces `(n_x, n_y)` |
| ranges | $\varphi \in [0, \pi]$, $\theta \in [0, \pi/2]$; planar 2D anchoring is $\theta = \pi/2$ |
| `seed` | `np.random.default_rng(seed)`; `None` = fresh randomness |

## 2D functions

### `random_2d_boundaries`

```python
random_2d_boundaries(resolution, dimensions, seed=None, ignore_faces=None)
```

White noise per boundary point: $\varphi \sim U[0,\pi]$, $\theta \sim U[0,\pi/2]$ on the four side faces.

### `smooth_random_2d_boundaries`

```python
smooth_random_2d_boundaries(resolution, dimensions, seed=None, ignore_faces=None, scale=3.0)
```

White noise Gaussian-smoothed (wrap mode) with `sigma = scale·resolution` samples, then rescaled to the full range: $\varphi \in [0,\pi]$, $\theta \in [0,\pi/2]$. The docstring's reason: per-pixel noise averages out in the elastic field; a correlation length `scale` (µm) gives large director fluctuations the bulk can follow.

### `perlin_2d_boundaries`

```python
perlin_2d_boundaries(resolution, dimensions, seed=None, ignore_faces=None, scale=3.0)
```

1-D Perlin gradient noise per face ([`_perlin_1d`](#internal-helpers), lattice spacing `scale·resolution` samples), mapped to $\varphi \in [0,\pi]$. $\theta = \pi/2$ everywhere (in-plane anchoring; only $\varphi$ is random).

### `sinus_2d_boundaries`

```python
sinus_2d_boundaries(resolution, dimensions, seed=None, ignore_faces=None,
                    n_periods=1, phase_shift=0.0)
```

x-faces free; y-faces sinusoidal in x:

$$\varphi_{y_{\min}}(x) = \tfrac{\pi}{2} + \tfrac{\pi}{2}\sin(2\pi n\,x/s_x),\qquad
\varphi_{y_{\max}}(x) = \tfrac{\pi}{2} + \tfrac{\pi}{2}\sin(2\pi n\,x/s_x + \text{phase\_shift}).$$

`phase_shift = 0` gives the same pattern top and bottom (pure x-variation in the bulk); `π` gives opposite patterns. `face_theta` is `None` on every face. `seed` is accepted and ignored.

### `sinus_random_2d_boundaries`

```python
sinus_random_2d_boundaries(resolution, dimensions, seed=None, ignore_faces=None,
                           n_periods=1, phase_shift=0.0, noise_level=0.5, scale=10.0)
```

As `sinus_2d_boundaries`, plus independent smooth noise $\eta(x) \in [-1, 1]$ on each y-face (Gaussian, `sigma = scale·resolution`), then clipped: $\varphi = \operatorname{clip}(\varphi_{\sin} + \text{noise\_level}\cdot\pi\cdot\eta,\ 0,\ \pi)$. `noise_level = 0` reproduces the pure sinus.

### `defect_2d_boundaries`

```python
defect_2d_boundaries(resolution, dimensions, seed=None, ignore_faces=None,
                     scale=1.0, n_periods=0.0)
```

A winding pattern that forces a topological defect inside: $\varphi(\mathbf r) = (m\,\operatorname{atan2}(y-y_c,\,x-x_c) + \psi_0) \bmod \pi$ about the cell centre, evaluated on the four side faces. The parameter names are reused: `scale` is the winding number $m$ (1.0 = one +1 defect), `n_periods` is $\psi_0/\pi$ (0 = radial, 0.5 = azimuthal). $\theta = \pi/2$. `seed` is ignored.

## 3D functions

### `random_3d_boundaries`

```python
random_3d_boundaries(resolution, dimensions, seed=None, ignore_faces=None)
```

White noise on all six faces, $\varphi \sim U[0,\pi]$, $\theta \sim U[0,\pi/2]$.

### `perlin_3d_boundaries`

```python
perlin_3d_boundaries(resolution, dimensions, seed=None, ignore_faces=None, scale=2.0,
                     same_opposite_faces=None)
```

Smooth random faces. Despite the name this is **Gaussian-smoothed noise** ([`_smooth_face`](#internal-helpers), `sigma = scale·resolution`), not Perlin noise. $\varphi \in [0,\pi]$, $\theta \in [0,\pi/2]$.

| parameter | default | meaning |
|---|---|---|
| `scale` | `2.0` | smoothing length in µm |
| `same_opposite_faces` | `[False, False, False]` | per axis `[x, y, z]`: when `True` the max face copies the min face |

### `sinus_3d_boundaries`

```python
sinus_3d_boundaries(resolution, dimensions, seed=None, ignore_faces=None, n_periods=1)
```

Variation along x only. y-faces get $\varphi = \pi/2 + (\pi/2)\sin(2\pi n x/s_x)$ (θ free); z-faces get $\theta = \pi/4 + (\pi/4)\sin(2\pi n x/s_x)$ (φ free); x-faces always free. The docstring asks for `ignore_faces=[T,T,F,F,F,F]` in the JSON. `seed` is ignored.

### `competing_3d_boundaries`

```python
competing_3d_boundaries(resolution, dimensions, seed=None, ignore_faces=None, scale=1.0)
```

Smooth random $\varphi \in [0,\pi]$ on every face, with $\theta$ ranges that compete across face pairs to frustrate the bulk:

| face | θ range | bias |
|---|---|---|
| `x_min`, `x_max` | [0, π/2] | none |
| `y_min` | [0, π/4] | homeotropic |
| `y_max` | [π/4, π/2] | planar |
| `z_min` | [π/4, π/2] | planar |
| `z_max` | [0, π/4] | homeotropic |

The docstring notes that with a cholesteric `q0` along x this gives orthogonal θ gradients in y and z.

## Internal helpers

| name | one line |
|---|---|
| `_smooth_face(rng, shape, sigma)` | uniform noise, `gaussian_filter(sigma, mode="wrap")` if `sigma > 0`, rescaled to [0, 1] |
| `_perlin_1d(rng, n, wavelength)` | 1-D gradient noise: random slopes on a lattice of spacing `max(2, round(wavelength))`, smootherstep fade $6u^5-15u^4+10u^3$, rescaled to [0, 1] |

## CLI (`__main__`)

Plots the six faces of a `perlin_3d_boundaries` pattern (top row φ with `hsv`, bottom row θ with `plasma`; free faces grey).

| flag | default | meaning |
|---|---|---|
| `--path` | `None` | design folder; reads `["reservoir"]["sizes"]`, `["reservoir"]["resolution"]` and, when present, `boundary_scale`, `boundary_seed` |
| `--dimensions` | `10 10 10` | `sx sy sz` in µm (ignored with `--path`) |
| `--resolution` | `5` | points per µm (ignored with `--path`) |
| `--scale` | `2.0` | smoothing length; with `--path`, replaced by `boundary_scale` only when left at 2.0 |
| `--seed` | `None` | RNG seed; with `--path`, `boundary_seed` fills it when not given |
| `--out` | `boundary_perlin.png` | output PNG; with `--path` and the default name, `<path>/figures/boundary_perlin.png` |

```bash
python functions_boundaries.py --dimensions 20 10 4 --resolution 5 --scale 2 --seed 1
```

`--path` needs a **3-element** `reservoir.sizes`; a 2D design (`[sx, sy]`) fails at the unpacking of `dims`.
