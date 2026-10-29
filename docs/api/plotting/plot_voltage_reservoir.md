# `plotting/plot_voltage_reservoir.py`

Figures for the **voltage-electrode reservoir** (the electrostatic LC reservoir driven by boundary electrodes; see [`scripts/run_voltage_reservoir.py`](../scripts/run_voltage_reservoir.md)). Reads `simulation/voltage_reservoir.npz` (saved by `VoltageReservoir.save()`) and the FDTD monitors in `simulation/`, and writes every figure to `<folder>/figures/`. All 2-D fields are the mid-z slice.

!!! warning "Legacy"
    `class_voltage_reservoir.py`, which defines `VoltageReservoir`, was deleted in commit `4d17990` (2026-07-28, "Strip root to a bare focusProject-style SimpleSim wrapper"), and `scripts/run_voltage_reservoir.py` still imports it. No new `voltage_reservoir.npz` can be produced on this branch; the script can only replot existing ones (for example in `data/2_2D_electrodes/simulation/`, `data/3_3D_cube_mnist/simulation/`).

The director is drawn as headless line segments because it is a headless vector (n ≡ −n).

## Command line

```text
python plotting/plot_voltage_reservoir.py --path PATH
```

| flag | default | meaning |
|---|---|---|
| `--path` | **required** | design folder |

**Inputs:**

| file | keys |
|---|---|
| `<folder>/simulation_data.json` | `object_order`; monitors with `class: "monitor"` and `type: "1Ddft"` or `"2Ddft"`; a 1Ddft monitor's `position.size` |
| `<folder>/simulation/voltage_reservoir.npz` | `V` `(nx, ny, nz)`, `E` `(3, nx, ny, nz)`, `phi` `(nx, ny, nz)`, `sizes`, optional `voltages_x_min`, `voltages_x_max`, `voltages_y_min`, `voltages_y_max` |
| `<folder>/simulation/<key>.npz` | `Ex`, `Ey` for each 1Ddft / 2Ddft monitor |

**Outputs** in `<folder>/figures/` (140 dpi):

| file | function |
|---|---|
| `potential.png` | [`plot_potential`](#plot_potential) |
| `E_vectors.png` | [`plot_e_vectors`](#plot_e_vectors) |
| `E_amplitude.png` | [`plot_e_amplitude`](#plot_e_amplitude) |
| `E_angle.png` | [`plot_e_angle`](#plot_e_angle) |
| `director_field.png` | [`plot_director`](#plot_director) |
| `<1Ddft key>.png` | [`plot_sensor`](#plot_sensor), first 1Ddft monitor in `object_order` with an npz |
| `<2Ddft key>.png` | [`plot_reservoir_dft`](#plot_reservoir_dft), every 2Ddft monitor with an npz |

```bash
python plotting/plot_voltage_reservoir.py --path data/2_2D_electrodes
```

![Director field](img/director_field_1_2D_electrodes.png)

*Example `director_field.png` of `data/1_2D_electrodes` (2026-06-03). That design's `voltage_reservoir.npz` now sits in `simulation_gpu/`, which this script does not read.*

## Functions

### `plot_all`

```python
plot_all(folder: str | Path) -> list[Path]
```

Loads the JSON and `voltage_reservoir.npz`, writes every figure above and returns their paths. Raises `FileNotFoundError` ("run run_voltage_reservoir.py first") if `voltage_reservoir.npz` is missing.

### `plot_potential`

```python
plot_potential(folder: Path, data: dict) -> Path
```

V heatmap (`RdBu_r`, symmetric about 0) with the electrodes drawn as dots on each in-plane face, coloured by sign (crimson > 0, navy < 0, white = 0) and labelled with their voltage. Electrodes are placed at equal pitch along the face. Writes `potential.png`.

### `plot_e_vectors`

```python
plot_e_vectors(folder: Path, data: dict, stride: int = 4) -> Path
```

In-plane \|E\| = √(Ex² + Ey²) on a log colour scale (`inferno`; vmin = max(smallest positive, 1e-4 · max)), with unit-length cyan arrows every `stride` cells. Writes `E_vectors.png`.

### `plot_e_amplitude`

```python
plot_e_amplitude(folder: Path, data: dict) -> Path
```

In-plane \|E\| on the same log scale, without arrows. Writes `E_amplitude.png`.

### `plot_e_angle`

```python
plot_e_angle(folder: Path, data: dict) -> Path
```

atan2(Ey, Ex) in [−π, π] with the cyclic `hsv` map. Writes `E_angle.png`.

### `plot_director`

```python
plot_director(folder: Path, data: dict, stride: int = 4) -> Path
```

φ wrapped to [−π, π) as an `hsv` background (alpha 0.65), with black director segments (cos φ, sin φ) every `stride` cells. Writes `director_field.png`.

### `plot_reservoir_dft`

```python
plot_reservoir_dft(folder: Path, sensor_key: str, sensor: dict) -> Path
```

\|Ex\|² + \|Ey\|² of a 2Ddft monitor (first frequency if 3-D) in cell-index coordinates. Writes `<sensor_key>.png`.

### `plot_sensor`

```python
plot_sensor(folder: Path, sensor_key: str, sensor: dict, sim_args: dict) -> Path
```

I(y) = \|Ex\|² + \|Ey\|² of a 1Ddft monitor (first frequency if 2-D) against y ∈ [−size/2, size/2], with the peak and the integral in the title. Writes `<sensor_key>.png`.

## Internal helpers

| helper | what it does |
|---|---|
| `_load_voltage(folder)` | `simulation/voltage_reservoir.npz` as a dict; `FileNotFoundError` if missing |
| `_load_sensor(folder, sim_args)` | `(key, data)` of the first 1Ddft monitor in `object_order` whose npz exists, else `None` |
| `_mid_z(arr)` | `arr[..., nz // 2]` |

## Notes

- The module docstring says "five figures" and names the output-sensor figure `opt_sensor.png`; the code writes six fixed figures plus one per monitor, and names monitor figures by their key.
- All E-field plots use the in-plane components only; Ez is ignored.
- Only the legacy `simulation/` directory is read, not `simulation_<backend>/`.
- Arrow and segment positions use `linspace` from edge to edge, while `imshow` puts cell centres half a cell inside the edges, so the glyphs are offset from the cells by up to half a cell.
