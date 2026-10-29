# `plotting/plot_ampsweep_components.py`

Output amplitude per polarization and total intensity against drive, from an amplitude sweep. Reads `<path>/datasets/<stem>.npz`, or its `.parts` directory if the sweep has not been assembled.

The default readout is the near2far map at **one** wavelength (the signal line, 0.55), packed `[Ex | Ey | Ez]` along the far-field column (by [`_gen_common`](../data_gen/gen_common.md), per the module docstring). Per component the amplitude is ‖E_c‖₂ over the far-field points, and the intensity is Σ_c amplitude_c², so the two panels are consistent. Ez is the pump's polarization with a fixed source, so its curve should be flat; it is plotted as the control (a slope on Ez would mean the signal leaks into the pump channel). With `--from-m2` the readout is `monitor_2` over all 61 wavelengths, where Ez is dominated by the pump and shows its depletion.

Both panels carry a linear-medium reference anchored at the lowest drive.

## Command line

```text
python plotting/plot_ampsweep_components.py [--path PATH] [--stem STEM]
       [--label LABEL] [--from-m2] [--out OUT]
```

| flag | default | meaning |
|---|---|---|
| `--path` | `/home/ziga/Orion/resevoir/data/reservoir_types/block_iso_gain/02` | design directory |
| `--stem` | `amp_sweep` | dataset stem |
| `--label` | `"block_iso_gain/02 (pulsed pump)"` | suptitle label |
| `--from-m2` | off | use `monitor_2` summed over all wavelengths instead of the single-wavelength near2far readout |
| `--out` | `<repo>/data/reservoir_types/ampsweep_components_02.png` | figure path |

**Inputs:** `datasets/<stem>.npz` (`outputs`, `inputs`), else `datasets/<stem>.npz.parts/part_*.npz` (`output`, `inp`); with `--from-m2`, only the parts (`inp`, `m2_Ex`, `m2_Ey`, `m2_Ez`).
**Outputs:** `<out>` (160 dpi) and `<out>.pdf`; a table of \|Ex\|, \|Ey\|, \|Ez\|, intensity and Ey over the linear reference per drive.

| panel | content |
|---|---|
| left | \|Ex\|, \|Ey\|, \|Ez\| against drive (log–log), linear reference through Ey at the lowest drive, annotation on the Ez line |
| right | total intensity, signal-only intensity Ex² + Ey², the pump floor (median Ez²) and an A² reference through the signal; arrow at the drive where the signal overtakes the pump |

```bash
python plotting/plot_ampsweep_components.py --path <design>
python plotting/plot_ampsweep_components.py --path <design> --stem amp_sweep --from-m2
```

## Functions

### `load_sweep`

```python
load_sweep(path, stem) -> tuple[np.ndarray, np.ndarray]
```

`(levels, amps[n_lvl, 3])` from the assembled npz or, if missing, straight from the parts (`SystemExit` if neither exists). `outputs` is split into three equal blocks; sorted by drive.

### `load_sweep_m2`

```python
load_sweep_m2(path, stem) -> tuple[np.ndarray, np.ndarray]
```

`(levels, amps[n_lvl, 3])` from the parts' `m2_<comp>` arrays, each the L2 norm over **all** wavelengths and points. `SystemExit` if there are no parts.

### `main`

```python
main() -> None
```

## Notes

- The intensity reference is anchored on the signal (Ex² + Ey²), not on the total: at low drive the total is mostly the fixed pump, and an A² line through it would make a linear medium look saturated.
- If the signal never exceeds the pump floor, `np.argmax(sig > pump)` returns 0 and the "signal overtakes the pump" arrow points at the lowest drive.
- The Ez annotation is anchored at x = 30, fixed in the code.
