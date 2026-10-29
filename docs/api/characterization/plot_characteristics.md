# `plot_characteristics`

`characterization/plot_characteristics.py` — convenience CLI that characterizes
one design and saves every figure. It delegates to
[`plotting.plot_main.PlotMain`](../plotting/plot_main.md), which owns a
[`Validator`](class_reservoir_validator.md#validator) and runs the analyses
(reusing `stats_data/` caches) before plotting.

## Command line

```bash
python characterization/plot_characteristics.py --path data/lasing_testing/02_adding_pump
```

| flag | default | meaning |
|---|---|---|
| `--path` | required | design folder (repo-relative or absolute) |
| `--out` | `None` → `<path>/figures` | figure directory, passed to `PlotMain(fig_dir=...)` |
| `--skip-cached` | off | passed as `skip_cached=True`: re-run every analysis, ignore `stats_data/` |

Only these three flags exist here. For a polarization slice, `--max-order`,
`--rel-thresh` or a dataset `--suffix`, run `python plotting/plot_main.py`
directly (it exposes all of them).

**Outputs.** The figures `PlotMain.run()` saves (see the plotting reference),
then a short summary: `[MODES] rank, n_eff, f_in/f_out` from
`results["m1_bla"]`, `[IPC <key>] total, nonlinear_fraction` for each of
`n6` (real NN states), `n6_field` and `n6_intensity` (complex optical states)
that exists, and `[done] N figures saved to <dir>`. (Before commit `95fc2db`
only `n6` was printed; before `e4b5a0f` the script could not import
`plot_main`.)

## Functions

### `main`

```python
main() -> int
```

Parses the flags, inserts `characterization/` and the repo root on `sys.path`,
builds `PlotMain(args.path, fig_dir=args.out, skip_cached=args.skip_cached)`,
calls `run()`, prints the summary and returns 0.
