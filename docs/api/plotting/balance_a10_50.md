# `plotting/balance_a10_50.py`

Balance Scale classification accuracy at drive range 10–50, iso 05 against LC 05b. Intensity readout, all three polarizations, both sensors (n2f far field and `monitor_2`), swept over the number of detectors. The readout and split protocol are those of [`scripts/train_balance_scale_readout.py`](../scripts/train_balance_scale_readout.md) ([`features`](../scripts/train_balance_scale_readout.md#features), [`softmax_ridge`](../scripts/train_balance_scale_readout.md#softmax_ridge)).

A plain script with no command line. **It draws no figure**: it prints a Markdown table and saves a stats file.

```bash
python plotting/balance_a10_50.py
```

**Inputs** (`SETS`):

| design | file |
|---|---|
| iso 05 | `<REPO>/data/reservoir_types/res_iso_gain/05/datasets/balance_scale_4src_a10_50.npz` |
| LC 05b | `/home/ziga/Lips_project/reservoir_runs/reservoir_types/res_lc_gain/05b/datasets/balance_scale_a10_50.npz` |

Keys: `labels`, `outputs` (n2f, `(n, 3·npix)`), `m2_freqs`, `m2_Ex`, `m2_Ey`, `m2_Ez`, optional `amp_range`. The `monitor_2` readout is the comb bin closest to 0.55 µm.

**Outputs:** `<REPO>/data/reservoir_types/stats_balance_a10_50.npz` (`rows`: dict `(design, sensor, N)` → `(mean acc, std, N used)`), and a printed table `| N detectors | iso 05 n2f | iso 05 out | LC 05b n2f | LC 05b out |`.

## Settings

| constant | value |
|---|---|
| `COMPS` | `["Ex", "Ey", "Ez"]` |
| `NPTS` | `[10, 25, 50, 100, 200]` detector counts |
| `REPEATS` | `5` random detector subsets per N (seed `1000·N + r`) |
| `TEST_FRAC` | `0.3`; one fixed split (seed 0) for all N |
| `RIDGE` | `1e-3` |
| `LAM` | `0.55` µm |

## Notes

- `REPO` is the absolute path `/home/ziga/Nextcloud/Doktorski/Projects/Reservoir/gitcode`.
- The spread over repeats measures the detector-subset choice only; the train/test split is the same for every repeat.
