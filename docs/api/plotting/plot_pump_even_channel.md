# `plotting/plot_pump_even_channel.py`

The pump line as an **even-order** readout channel, from a coupled amplitude sweep of `block_iso_gain/02`. Design 02 overlaps a 450 nm Ez pump pulse with a 550 nm Ey signal. They share no field component and no wavelength, so they couple **only through the dye populations**: the signal depletes N3 by stimulated emission, the extra N1 absorbs more pump, and the transmitted pump falls. Depletion follows signal intensity, so the pump channel carries A², A⁴, … — the even half of the polynomial basis that a field readout of an (almost) odd-symmetric medium cannot reach.

!!! note "Read the pump line"
    With `dlam = 0.005` the pump occupies only 0.445–0.455 µm, so at the signal line (0.55) there is no pump left to modulate (\|Ez\| ~ 1e-4). The single-wavelength near2far readout (0.55 by default) throws this whole channel away. It survives in the `monitor_2` extras, which keep all 61 wavelengths.

## Command line

```text
python plotting/plot_pump_even_channel.py [--path PATH] [--stem STEM]
       [--baseline BASELINE] [--lam-pump LAM_PUMP] [--lam-signal LAM_SIGNAL]
       [--fit-max FIT_MAX] [--out OUT]
```

| flag | default | meaning |
|---|---|---|
| `--path` | `/home/ziga/Orion/resevoir/data/reservoir_types/block_iso_gain/02` | design directory |
| `--stem` | `amp_sweep_coupled` | dataset stem; parts are read from `datasets/<stem>.npz.parts/part_*.npz` |
| `--baseline` | `None` | pump-only `monitor_2` npz (the A = 0 point) |
| `--lam-pump` | `0.45` | pump line (µm) |
| `--lam-signal` | `0.55` | signal line (µm) |
| `--fit-max` | `20.0` | fit the depletion exponent below this drive, before saturation bends it |
| `--out` | `<repo>/data/reservoir_types/pump_even_channel_02.png` | figure path |

**Inputs:** the sweep parts (keys `inp`, `m2_freqs`, `m2_Ez`, `m2_Ey`; one drive per part) and, with `--baseline`, a `monitor_2` npz with `freqs` and `Ez`.

**Outputs:** `<out>` (160 dpi) and `<out>.pdf`, plus a table of drive, pump \|Ez\|, depletion, local slope and signal \|Ey\|, and the fitted low-drive exponent.

| panel | content |
|---|---|
| left | transmitted pump ‖Ez‖ at the pump line against drive, with the A = 0 level and the attenuation at the top drive |
| right | depletion 1 − Ez/Ez(A=0) against drive (log–log), with an A² reference and the exponent fitted below `--fit-max` |

```bash
python plotting/plot_pump_even_channel.py --path <design> --stem amp_sweep_coupled \
    --baseline <simulation_gpumeep/monitor_2_<pumponly suffix>.npz>
```

## Functions

### `line_norm`

```python
line_norm(arr, lam_axis, lam) -> float
```

L2 norm of `arr` at the wavelength bin closest to `lam` (first axis = wavelength).

### `main`

```python
main() -> None
```

Builds the figure and the table.

## Notes

- **`--baseline` is effectively required.** Without it, the A = 0 level is the lowest drive's own value, so its depletion is exactly 0: `log(0)` enters the exponent fit and the A² reference line is zero on a log axis.
- The parts directory is read directly; an assembled `<stem>.npz` is not used.
- The attenuation annotation is placed at x = 3 (data units), fixed in the code; the suptitle names `block_iso_gain/02 coupled` as fixed text.
