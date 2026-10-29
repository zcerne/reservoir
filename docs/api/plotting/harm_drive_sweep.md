# `plotting/harm_drive_sweep.py`

Harmonic distortion against drive level for every two-tone harmonics set on disk. Per the module docstring, block 01 gives the only three-point drive series (a10/a50/a100, Jul-31 old geometry, single-frequency n2f readout with valid 600-feature outputs); iso 05 has a1/a10; LC 05b has a50 only. All sets use tones f1 = 3, f2 = 5, 64 phase steps, n2f sensor.

A plain script with no command line.

```bash
python plotting/harm_drive_sweep.py
```

**Inputs** (`SETS`):

| design | drive | file |
|---|---|---|
| block 01 | 10, 50, 100 | `/home/ziga/Lips_project/reservoir_runs/reservoir_types/block_iso_gain/01/datasets/harmonics_a<drive>.npz` |
| iso 05 | 1 | `<REPO>/data/reservoir_types/res_iso_gain/05/datasets/harmonics.npz` |
| iso 05 | 10 | `<REPO>/data/reservoir_types/res_iso_gain/05/datasets/harmonics_a10.npz` |
| LC 05b | 50 | `/home/ziga/Lips_project/reservoir_runs/reservoir_types/res_lc_gain/05b/datasets/harmonics_a50.npz` |

Each file needs `outputs` and `tones`. Every file must exist.

**Outputs** (in `<REPO>/data/reservoir_types/`): `stats_harm_drive_sweep.npz` (`rows`: dict `(design, drive, readout)` → `harmonic_specter` result) and `harm_drive_sweep.png`:

| panel | content |
|---|---|
| left | field-readout distortion fraction against drive, per design (log–log) |
| middle | field-readout harmonic (solid) and intermod (dashed) power as a fraction of the total, against drive |
| right | block 01 field spectrum, bins 1–16, at a10/a50/a100 side by side, normalised to the total power |

![Harmonic distortion vs drive](img/harm_drive_sweep.png)

*Example output (2026-08-07).*

Analysis: [`n4.harmonic_specter`](../characterization/n4_harmonics_distortion.md#harmonic_specter)`({"outputs": Y, "tones": tones}, max_order=6)` for Y = the field and Y = \|field\|². The intensity results are printed and saved but not plotted.

## Notes

- The script passes only `outputs` and `tones`; any other key of the dataset (e.g. `t`) is not used.
- `REPO` and the lips paths are absolute.
