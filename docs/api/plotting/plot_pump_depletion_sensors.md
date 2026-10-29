# `plotting/plot_pump_depletion_sensors.py`

Pump-line depletion against drive, measured in the **far field** (n2f) and **in the cell** (`monitor_2`). `monitor_2` sits inside `guide_2`, so it is a diagnostic an experiment cannot place; the far field at 200 µm is what a detector sees. If the depletion survives the near-to-far transform, the even-order pump channel is measurable, not merely present.

The sweep must have been written with the whole comb in the n2f readout (`--n2f_lam all`); with the historical single-wavelength readout the pump line is absent from `outputs`. The A = 0 points come from the pump-only run at the same pump amplitude.

## Command line

```text
python plotting/plot_pump_depletion_sensors.py --sweep SWEEP --n2f-baseline N2F_BASELINE
       --m2-baseline M2_BASELINE [--lam-pump LAM_PUMP] [--n-lam N_LAM]
       [--n-points N_POINTS] [--fit-max FIT_MAX] [--out OUT]
```

| flag | default | meaning |
|---|---|---|
| `--sweep` | **required** | assembled sweep npz (`inputs`, `outputs`, `m2_Ez`) |
| `--n2f-baseline` | **required** | pump-only `n2f_map` npz (`lams`, `EH`) |
| `--m2-baseline` | **required** | pump-only `monitor_2` npz (`freqs`, `Ez`) |
| `--lam-pump` | `0.45` | pump line (µm) |
| `--n-lam` | `61` | comb wavelengths |
| `--n-points` | `200` | far-field points |
| `--fit-max` | `20.0` | upper drive for the exponent fit |
| `--out` | `<repo>/data/reservoir_types/pump_depletion_sensors_02.png` | figure path |

**Outputs:** `<out>` (160 dpi) and `<out>.pdf`; a table of the pump \|Ez\| and depletion per drive for both sensors.

| panel | content |
|---|---|
| left | transmitted pump relative to A = 0 against drive, both sensors |
| right | depletion against drive (log–log), with the exponent fitted below `--fit-max` per sensor and an A² reference |

```bash
python plotting/plot_pump_depletion_sensors.py --sweep <amp_sweep_alllam.npz> \
    --n2f-baseline <n2f_map_pumponly.npz> --m2-baseline <monitor_2_pumponly.npz>
```

## Functions

### `main`

```python
main() -> None
```

The n2f Ez block is `outputs[:, 2·n_lam·n_pts : 3·n_lam·n_pts]` reshaped to `(n_lam, n_pts)`; the pump bin is the one closest to `--lam-pump` on the grid λ = 1/linspace(1/0.6, 1/0.4, n_lam). The n2f baseline is ‖`EH[i_pump, -1, :, 2]`‖.

## Notes

- The comb range 0.4–0.6 µm is fixed in the code (there is no `--lam-range`).
- *Inference:* the baseline index `EH[i_lam, -1, :, 2]` assumes the `n2f_map` layout `(n_lam, …, n_points, components)` with component 2 = Ez; the layout is not checked.
- The exponent fit fails if no drive ≤ `--fit-max` has positive depletion.
- The suptitle is fixed text naming `block_iso_gain/02`.
