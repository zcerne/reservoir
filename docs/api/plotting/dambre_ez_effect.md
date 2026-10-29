# `plotting/dambre_ez_effect.py`

Effect of the Ez channel on Dambre IPC: intensity and field readout with Ex, Ey only against Ex, Ey, Ez, for iso 05 and LC 05b (1000 probes, drive 50, n2f sensor, `max_degree` 5).

Channels are **matched at k = 40** in every cell. Dropping Ez removes a third of the raw columns, and IPC totals grow with channel count, so without matching the comparison would measure the channel budget rather than Ez.

A plain script with no command line.

```bash
python plotting/dambre_ez_effect.py
```

**Inputs** (`SETS`):

| design | file |
|---|---|
| iso 05 | `<REPO>/data/reservoir_types/res_iso_gain/05/datasets/ipc_4src_a50.npz` |
| LC 05b | `/home/ziga/Lips_project/reservoir_runs/reservoir_types/res_lc_gain/05b/datasets/ipc_4src_a50.npz` |

`outputs` must be `(M, 3 · npix)`, packed `[Ex | Ey | Ez]`.

**Outputs** (in `<REPO>/data/reservoir_types/`): `stats_dambre_ez_effect.npz` (`rows`: dict `(design, "Ex,Ey" | "Ex,Ey,Ez", readout)` → `{res, k, rank}`) and `dambre_ez_effect.png` (2 × 2: readout × design, two bars per degree).

## Settings

| constant | value |
|---|---|
| `COMPS` | `["Ex", "Ey", "Ez"]` |
| `KEEPS` | `{"Ex,Ey": ["Ex", "Ey"], "Ex,Ey,Ez": ["Ex", "Ey", "Ez"]}` |
| `MAXDEG`, `K_MATCH` | `5`, `40` |

## Internal helpers

| helper | what it does |
|---|---|
| `reduce_k(X, k)` | same as in [`dambre_drive_sweep`](dambre_drive_sweep.md#internal-helpers) |

## Notes

- `reduce_k` keeps at most the numerical rank, so a cell whose rank is below 40 gets fewer channels. The suptitle says the Ex,Ey field is rank-limited to 23/24; that text is fixed, not computed.
- Both input files must exist; there is no missing-file handling.
