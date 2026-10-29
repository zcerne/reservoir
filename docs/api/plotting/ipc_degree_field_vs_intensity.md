# `plotting/ipc_degree_field_vs_intensity.py`

Dambre IPC degree spectrum, field readout against intensity readout, for two designs side by side. Uses the repository's own [`n6_dambre.dambre_ipc`](../characterization/n6_dambre.md#dambre_ipc) and the PCA reduction of [`plot_ipc_by_drive`](plot_ipc_by_drive.md), so the bars compare directly with the `n6_dambre_ipc_*` figures.

**The parity split is the point.** \|E\|² is even in the drive, so the intensity readout has exactly zero capacity at every odd degree (0.00, not small). The field is nearly odd, so it carries the odd degrees and reaches even ones only through a weak even component of the medium. The two readouts cover complementary halves of the target family, and neither total means much alone.

The module docstring warns that large even-degree **field** bars can come from tiny even-degree variance: capacity is set by SNR, not amplitude, and in noiseless FDTD an even component at 1e-4 of the amplitude is still perfectly readable. It would vanish under realistic detector noise.

## Command line

```text
python plotting/ipc_degree_field_vs_intensity.py [--paths PATHS [PATHS ...]]
       [--labels LABELS [LABELS ...]] [--drive DRIVE] [--max-degree MAX_DEGREE]
       [--out OUT]
```

| flag | default | meaning |
|---|---|---|
| `--paths` | `/home/ziga/Lips_project/reservoir_runs/reservoir_types/block_iso_gain/01`, `/home/ziga/Lips_project/reservoir_runs/05_cav_4src` | reservoir directories holding `datasets/` |
| `--labels` | `"01 block + gain"`, `"05 cavity"` | legend labels |
| `--drive` | `100` | drive tag |
| `--max-degree` | `5` | highest target degree |
| `--out` | `<repo>/data/reservoir_types/ipc_degree_field_vs_intensity.png` | figure path |

**Inputs:** `<path>/datasets/ipc_4src_a<drive>.npz` (`inputs`, `outputs`) for each path.
**Outputs:** `<out>` (160 dpi), `<out>.pdf`, and `<out>.json` with `{"drive", "max_degree", "results": [{design, mode, total, nonlinear_fraction, ceiling, by_degree}]}`. A table is printed.

```bash
python plotting/ipc_degree_field_vs_intensity.py
python plotting/ipc_degree_field_vs_intensity.py --drive 100 --max-degree 5
```

![Field vs intensity IPC](img/ipc_degree_field_vs_intensity.png)

*Example output with the defaults (2026-08-11).*

## Functions

### `main`

```python
main() -> None
```

For each (path, label): loads the dataset, reduces field and \|field\|² with `_reduce_state`, runs `dambre_ipc(max_degree=…, max_features=Xr.shape[1])`. Draws two panels (field, intensity) with one bar group per design, annotated values, and the note "odd degrees are exactly zero" on the intensity panel. Called through `raise SystemExit(main())`.

## Module constants

`RUNS = /home/ziga/Lips_project/reservoir_runs`, `DEFAULT_PATHS`, `DEFAULT_LABELS`, `COLORS = ["#0a6ebd", "#d1701a"]`.

## Gotchas

- Only **two** colours are defined and the plot loop is `zip(labels, COLORS)`: a third `--paths` entry is computed but silently not drawn. The bar offsets also assume two designs.
- `--labels` and `--paths` are zipped without a length check; extra entries of the longer list are dropped.
- The default paths are absolute paths on the workbox's lips mount.
