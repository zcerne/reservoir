# `single_source_sweep.py`

Input–output (saturation) sweep: every source strip is driven at the **same** amplitude, one full FDTD run per level, and the norm of the readout is recorded. The level where the gain $g = \lVert\text{out}\rVert/\text{level}$ has dropped to about half its small-signal value is the amplitude-saturation point `amp_sat` used to choose the operating drive (RC Chat Notes, 2026-09-09).

Despite the name, every strip (or every `sweep_sources` entry) is driven: a single **input channel** spread across all strips.

## CLI

| flag | default | meaning |
|---|---|---|
| `--path` | — (required) | design folder |
| `--levels` | `0.1,0.3,1,3,10,30,100` | comma-separated drive amplitudes |
| `--out` | `<path>/datasets/single_source_sweep.npz` | output npz |
| `--assemble` | off | do not run FDTD; merge per-level npz files into one sorted file at `--out` |
| `--glob` | `<path>/datasets/sat4src_*.npz` | input pattern for `--assemble` |

```bash
python single_source_sweep.py --path data/lasing_testing/03_n2f_testing
python single_source_sweep.py --path <design> --levels 0.1,1,10,100
python single_source_sweep.py --path <design> --assemble          # merge sat4src_*.npz
```

Run from the repo root: the script inserts `os.getcwd()` into `sys.path` to import `data_gen._gen_common`.

## Procedure

1. `forward, n_strips, is_master = open_reservoir(path, ["Ey"])` (defaults: monitor_2 readout, diagnostic monitors dropped; see [`open_reservoir`](../data_gen/gen_common.md#open_reservoir)).
2. For each level: `E = np.full(n_strips, level)`; `out = forward(E)`. Every MPI rank runs the FDTD (a collective); only the master gets the readout.
3. Master prints `level`, `|out|`, `gain = |out|/level` and saves.

The readout is the `Ey` component of `monitor_2_<tag>.npz`, all its frequencies raveled, so $\lVert\text{out}\rVert$ is the norm over every wavelength bin and every pixel.

## Output

`np.savez(out, levels, out_norm, gain)`, each `(n_levels,)` float. `--assemble` concatenates `levels` and `out_norm` from every matched file (each may hold one or several levels), sorts by level, and recomputes `gain`.

## Gotchas

- No convergence check: the result trusts that the field has settled by the design's `dft_t_start` (RC Chat Notes).
- The output gain compresses much less than the inversion burns, because the unamplified throughput dominates the norm: for design 05 the output-based gain compressed about 11 % over the range where the inversion burned to half. Read saturation from the population burn, or subtract a gain-off reference (memory note `project_05_reservoir_operating_point`).
