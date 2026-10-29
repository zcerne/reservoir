# `plotting/plot_signalmod_levels.py`

All four Nd:YAG level populations over a whole run, for several drives (`signal_modulation/design01`). Level map (four-level scheme, JSON order):

| level | state | role |
|---|---|---|
| 1 | ground (⁴I₉/₂) | refilled by the drain, emptied by the pump |
| 2 | lower laser (⁴I₁₁/₂) | filled by stimulated emission, drained fast |
| 3 | upper laser (⁴F₃/₂) | stored energy; starts full (pre-inverted) |
| 4 | pump band (⁴F₅/₂) | transient, fed by 808 nm and dumped into 3 |

## Command line

```text
python plotting/plot_signalmod_levels.py <results_dir> <out.png> <amps>
```

| position | meaning |
|---|---|
| 1 | backend output directory holding `pop_monitor_a<amp>.npz` |
| 2 | figure path (parent directory created) |
| 3 | comma-separated integer drives, e.g. `1,22,46` |

All three are required (`sys.argv` indexing; missing ones raise `IndexError`).

**Inputs:** `pop_monitor_a<amp>.npz` with `t` and `N` `(n_steps, 4)` (the new, pre-summed population format).
**Output:** `<out.png>` (140 dpi): one row per drive; left, all four levels as a fraction of the total (`N[0].sum()`); right, levels 1 and 4 on a log scale (floored at 1e-9) with their end values. End fractions of every level are printed.

```bash
python plotting/plot_signalmod_levels.py \
    /home/ziga/Lips/resevoir/data/signal_modulation/design01/simulation_gpumeep \
    data/signal_modulation/design01/figures/levels.png 1,22,46
```

## Notes

- The suptitle is fixed text: "signal_modulation/design01 — Nd:YAG level populations, whole run".
- The total population is taken from the first time step.
