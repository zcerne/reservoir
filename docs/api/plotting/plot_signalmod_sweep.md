# `plotting/plot_signalmod_sweep.py`

Amplitude sweep of `signal_modulation/design01`: does the Nd:YAG crystal saturate? Steady-state DFT window (3000–6000), 1064 nm. Two readings of the same data: the **gain** out/in tends to 1 as the drive grows, while the **added** energy out − in is what the pump can supply per unit time.

## Command line

```text
python plotting/plot_signalmod_sweep.py <results_dir> <out.png>
```

| position | meaning |
|---|---|
| 1 | backend output directory with `monitor_1_a<amp>.npz` and `monitor_2_a<amp>.npz` |
| 2 | figure path (parent directory created) |

**Inputs:** every `monitor_2_a<amp>.npz` found (drive 10 is skipped: "the old pilot, different window"), and the matching `monitor_1_a<amp>.npz`; keys `freqs`, `Ey`, `Ez`.
**Output:** `<out.png>` (140 dpi), three panels:

| panel | content |
|---|---|
| transfer | output against input at 1064 nm (log–log), out = in line, and the small-signal gain line extrapolated from the lowest drive; points labelled by drive |
| gain | out/in against input |
| added energy | (out − in) / max(max(out − in), 1) against input |

A per-drive table (in, out, gain, added) is printed.

```bash
python plotting/plot_signalmod_sweep.py \
    /home/ziga/Lips/resevoir/data/signal_modulation/design01/simulation_gpumeep \
    data/signal_modulation/design01/figures/sweep.png
```

## Functions

### `power`

```python
power(mon, a, band=False) -> float
```

\|Ey\|² + \|Ez\|² of `<mon>_a<a>.npz`, summed over the monitor's spatial axis. With `band=False` (the only use) the value at the bin closest to 1.064 µm; with `band=True` the trapezoid integral over 1.02–1.11 µm in frequency.

## Notes

- The panel titles state results as fixed text ("gain falls 1.35 -> 1.0", "plateaus, then is lost in the noise").
- The added-energy normalisation divides by `max(max(added), 1)`: if the largest added energy is below 1, the curve is **not** normalised although the axis says so.
- `np.trapezoid` (in the unused `band=True` branch) requires NumPy ≥ 2.0.
