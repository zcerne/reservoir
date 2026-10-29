# `plotting/plot_pump_bleaching.py`

Inversion built by a short pump pulse against a block-spanning one, from pump-only runs of `block_iso_gain/02`. A short pump crosses the block as a thin sliver and leaves a decaying ramp, because it is gone before the leading edge can saturate. A pump long enough to span the block lets the front reach full inversion, where it **stops absorbing** (the absorption is saturable), so the rest of the pulse propagates into fresh medium: a bleaching front sweeps the block. Per the module docstring, the mean inversion goes from 29 % to 98 %.

The figure also shows the caveat: at 98 % the medium is nearly transparent to the pump, so the transmitted pump stops responding to population changes. For a pump channel that should report on the signal (an even-order readout), partial inversion is the useful operating point.

## Command line

```text
python plotting/plot_pump_bleaching.py --long LONG [--short SHORT] [--mid MID]
       [--mid-label MID_LABEL] [--times TIMES [TIMES ...]] [--out OUT]
```

| flag | default | meaning |
|---|---|---|
| `--long` | **required** | N3 map of the long (block-spanning) pump |
| `--short` | `None` | N3 map of the short pump; adds the third panel |
| `--mid` | `None` | a third map, e.g. the long pulse at lower pump amplitude |
| `--mid-label` | `"long pump, amplitude 50"` | legend label for `--mid` |
| `--times` | `50 100 125 150 200 300` | parsed but **not used** |
| `--out` | `<repo>/data/reservoir_types/pump_bleaching_02.png` | figure path |

**Inputs:** npz files with `x`, `t`, `n3`, as for [`plot_pumponly_inversion`](plot_pumponly_inversion.md) (N3 averaged over y; not written by any script in the repository).

**Outputs:** `<out>` (160 dpi) and `<out>.pdf`. With `--short`, the final block-mean inversion of both runs is printed.

| panel | content |
|---|---|
| left | long pump N3(x, t) map in % (0–100) |
| middle | final N3(x) profile of every given map, with a grey band at 40–70 % labelled "useful band for an Ez readout" |
| right (with `--short`) | block-mean inversion against time (interior \|x\| < 14.8 µm), with the full-inversion line and a note that the medium is then transparent to the pump |

```bash
python plotting/plot_pump_bleaching.py --long <n3_map_long.npz> --short <n3_map.npz>
```

![Pump bleaching](img/pump_bleaching_02.png)

*Example output `pump_bleaching_02.png` (2026-08-11).*

## Functions

### `load`

```python
load(npz) -> tuple
```

`(x, t, n3 / FULL · 100)` with `FULL = 30.0`.

### `main`

```python
main() -> None
```

Builds the figure described above.

## Notes

- Fixed in the code: the normalisation `FULL = 30`, the interior cut \|x\| < 14.8 µm (the STED block stops short of the last cells), the 40–70 % band, the annotation position `(-14, 55)`, the legend labels "long pump, amplitude 200" and "short pump, amplitude 200", and the suptitle "block_iso_gain/02 — inversion from the pump alone".
- The middle panel title says "three pump settings" also when only two maps are given.
