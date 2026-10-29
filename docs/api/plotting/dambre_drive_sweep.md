# `plotting/dambre_drive_sweep.py`

IPC against drive level for every available 4-source probe set, field and intensity readout, up to degree 5. It also answers "can 400 probes go to d5?" by re-measuring the same 1000-probe set subsampled to 400, which separates the probe-count effect from the drive effect.

`n6_dambre` zeroes capacities below a noise floor thr = 2F/M, so the probe count M enters twice: through the R² bias and through the threshold. At F = 40, thr = 0.08 for M = 1000 but 0.20 for M = 400, and high-degree capacity arrives as many small terms, exactly the ones a higher floor deletes.

A plain script with no command line and no functions besides two helpers; all settings are module constants.

```bash
python plotting/dambre_drive_sweep.py
```

**Inputs** (`SETS`):

| design | drive | file |
|---|---|---|
| iso 05 | 10, 50, 100 | `<REPO>/data/reservoir_types/res_iso_gain/05/datasets/ipc_4src_a<drive>.npz` |
| LC 05b | 50, 100 | `/home/ziga/Lips_project/reservoir_runs/reservoir_types/res_lc_gain/05b/datasets/ipc_4src_a<drive>.npz` |

`REPO` is the absolute path `/home/ziga/Nextcloud/Doktorski/Projects/Reservoir/gitcode`. Missing files are listed and skipped.

**Outputs** (in `<REPO>/data/reservoir_types/`):

| file | content |
|---|---|
| `stats_dambre_drive_sweep.npz` | `rows` (dict `(design, drive, readout)` → `{res, k, rank, M, md}`) and `ctrl` (dict `(M, readout)` → result) |
| `dambre_drive_sweep.png` | 2 × n_designs grid (rows: field, intensity), grouped bars per drive with totals in the legend |

## Settings

| constant | value | meaning |
|---|---|---|
| `MAXDEG` | `5` | degree for sets with M ≥ 1000; sets with fewer probes are measured and drawn to degree 3 only (`[to d3]` in the legend) |
| `K` | `40` | PCA channel cap |

## Internal helpers

| helper | what it does |
|---|---|
| `reduce_k(X, k)` | centre, SVD, keep `min(k, max(4, numerical rank))` PCA scores; returns `(scores, kept, rank)` |
| `run(U, X, readout, maxdeg=MAXDEG)` | intensity → `|X|²`; `reduce_k(·, K)`; `n6.dambre_ipc(max_degree=maxdeg, max_features=kept)`; returns `(res, kept, rank)` |

## Notes

- The channel count is capped at **k = 40** for every set (not M/10 as in [`plot_ipc_by_drive`](plot_ipc_by_drive.md)), so totals here are not directly comparable with figures made by the Validator or `plot_ipc_by_drive`.
- The probe-count control runs to degree 5 for both M = 1000 and M = 400 (the first 1000 and first 400 probes of iso 05, drive 50); only the drive-sweep figure caps 400-probe sets at d3. The control is printed and saved, not plotted.
- `CMAP` has entries for `"10 (meep)"` and `"10 (gpumeep)"` that no set uses.
