# `plotting/balance_block01_a50_100.py`

Balance Scale accuracy for `block_iso_gain/01` at drive range 50–100, with the same readout and protocol as [`balance_a10_50`](balance_a10_50.md) and [`scripts/train_balance_scale_readout.py`](../scripts/train_balance_scale_readout.md): intensity readout, three components, n2f and `monitor_2`, swept over detector count.

A plain script with no command line.

```bash
python plotting/balance_block01_a50_100.py
```

**Input:** `/home/ziga/Orion/resevoir/data/reservoir_types/block_iso_gain/01/datasets/balance_scale_4src_a50_100.npz` (`labels`, `outputs`, `m2_freqs`, `m2_Ex`, `m2_Ey`, `m2_Ez`). The key list and the label counts are printed.

**Outputs** (in `<REPO>/data/reservoir_types/`):

| file | content |
|---|---|
| `stats_balance_block01_a50_100.npz` | `rows`: dict `(sensor, N)` → `(mean acc, std, N used)` |
| `balance_block01_a50_100.png` | test accuracy (± std over detector subsets) against detector count, log x, one line per sensor ("n2f far screen", "monitor_2 (output guide)") |

Settings as in `balance_a10_50`: `NPTS = [10, 25, 50, 100, 200]`, `REPEATS = 5`, `TEST_FRAC = 0.3`, `RIDGE = 1e-3`, `LAM = 0.55`.

## Notes

- The chance line is drawn at 1/3 but labelled "chance (majority ~0.46)": the line is the uniform three-class chance, while the label quotes the majority-class rate. The two differ.
