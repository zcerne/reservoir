# `plotting/plot_signalmod_traces.py`

Point traces at the crystal exit for three drives (`signal_modulation/design01`). The DFT window starts at t = 3000, so for this CW experiment the useful part is the settled state: a flat envelope whose **level** is the observable, and whose growth with drive is (or is not) linear.

## Command line

```text
python plotting/plot_signalmod_traces.py [results_dir] [out.png]
```

| position | default |
|---|---|
| 1 | `/home/ziga/Lips/resevoir/data/signal_modulation/design01/simulation_gpumeep` |
| 2 | `/home/ziga/Nextcloud/Doktorski/Projects/Reservoir/gitcode/data/signal_modulation/design01/figures/traces_3amp.png` |

**Inputs:** `snap_point_a<amp>.npz` with `t`, `Ey`, `Ez`, for the fixed drives `CASES = [(1, "small"), (22, "medium"), (46, "large")]`.
**Output:** `<out.png>` (140 dpi), 3 × 2 panels: left, Ey and Ez over 40 time units (t = 4000–4040) to show the CW carrier; right, \|E\| = √(Ey² + Ez²) over the whole record with a 201-sample running mean and its median over t = 3500–5500 (the "steady level"). The suptitle compares each level with drive 1 and with the linear expectation. The same comparison is printed.

```bash
python plotting/plot_signalmod_traces.py
```

## Notes

- Drives, time windows and the smoothing length are fixed in the code.
- The default input path is the workbox's lips mount.
