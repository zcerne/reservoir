# `plotting/harm_sensors_05b.py`

Harmonic spectra of LC 05b at drive 50 from two sensors: the n2f far field and the `monitor_2` output line. The claim under test is that the sensor cannot change the spectrum. n2f is a linear map of the same fields, so every bin should land at the same relative power. Both readouts (field, \|E\|²) on both sensors, all three components.

A plain script with no command line.

```bash
python plotting/harm_sensors_05b.py
```

**Input:** `/home/ziga/Lips_project/reservoir_runs/reservoir_types/res_lc_gain/05b/datasets/harmonics_a50.npz` with `outputs` (n2f, `(64, 600)`), `m2_freqs`, `m2_Ex`, `m2_Ey`, `m2_Ez` (`(64, n_lam, n_pts)`), `tones`.

The monitor_2 readout is the comb bin closest to `LAM = 0.55` µm, all three components concatenated.

**Output:** `<REPO>/data/reservoir_types/harm_sensors_05b.png`: a 2 × 2 grid (rows: field, intensity; columns: n2f, monitor_2) of the relative power per sweep-DFT bin up to ν = 22, coloured by class (dc, fundamental, harmonic, intermod, other), bins above 3e-4 labelled. It then prints, per readout, the number of significant bins (> 1e-4 on either sensor) and the largest relative difference between the sensors.

Analysis: [`n4.harmonic_specter`](../characterization/n4_harmonics_distortion.md#harmonic_specter)`(..., max_order=6)`.

## Notes

- Powers are normalised per panel (to their sum), so the panels compare shapes, not absolute levels.
