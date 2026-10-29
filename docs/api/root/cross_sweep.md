# `cross_sweep.py`

Cross-saturation probe. One strip is driven at `--level`, every other strip at `--fixed` (near the saturation knee). If the channels share one inversion, changing the swept strip changes the gain seen by the fixed strips, and their output lobes move. That response is the input-pattern-dependent mixing a spatial reservoir computes with. The equal-drive sweep ([`single_source_sweep.py`](single_source_sweep.md)) probes only the common mode.

One FDTD run per call, so it is meant to be launched as an array (one level per task).

## CLI

| flag | default | meaning |
|---|---|---|
| `--path` | — (required) | design folder |
| `--strip` | `2` | **1-based** index of the swept strip (an inner strip has two neighbours and couples most) |
| `--level` | — (required) | amplitude of the swept strip |
| `--fixed` | `70.0` | amplitude of every other strip ("~ the knee") |
| `--out` | `<path>/datasets/cross_s<strip>_L<level>.npz` | summary npz |

```bash
python cross_sweep.py --path data/signal_modulation/05b_ampsweep --strip 2 --level 90 --fixed 70
```

Run from the repo root (the script inserts `os.getcwd()` into `sys.path`). Exits if `--strip` is outside `1..n_strips`.

## Procedure and output

`open_reservoir(path, ["Ey"])` → `E = full(n_strips, fixed)`, `E[strip-1] = level` → `out = forward(E)`. The master saves

| key | meaning |
|---|---|
| `level`, `fixed`, `strip` | the arguments |
| `E` | `(n_strips,)` drive vector |
| `out_norm` | $\lVert\text{out}\rVert$ over the Ey readout |

The y-profiles are not in this file. They are in the design's per-run monitor npz, `simulation_<backend>/monitor_2_<SIMPLESIM_SCRATCH_TAG>.npz` (tag default `fwd`), which the analysis reads. Each call overwrites that file unless `SIMPLESIM_SCRATCH_TAG` differs per call.

## Analysis note

For the 05b design the cross-coupling residual grew from 0.7 % to 11.4 % over A = 30→120 after an affine-in-A subtraction, which separates it from coherent-interference motion of the lobes (memory note `project_05_reservoir_operating_point`). The cross-sweep analysis itself is outside this file.
