# `_run_pumponly.py`

Runs one design with the **signal source silenced**, tagging every output file with a suffix. The pump alone sets the inversion, so the run shows how far the bleaching front gets and the pump-only population and field maps. The pump-only outputs sit next to the normal outputs in the same design folder, separated only by `--suffix`.

No design-folder copy: `SimulationData.load` takes an `overrides` dict that is shallow-merged into the JSON in memory. `run.py` has no flag for silencing a source, hence this shim.

```bash
python _run_pumponly.py data/reservoir_types/block_iso_gain/02 --suffix pumponly
```

## CLI

| flag | default | meaning |
|---|---|---|
| `design` (positional) | — | design folder |
| `--suffix` | `pumponly` | output-file tag (`Simulation(suffix=...)`) |
| `--source` | `source_1` | key of the source to silence |
| `--backend` | `gpumeep` | `meep` or `gpumeep` |
| `--pump-amp` | `None` | override `<pump>.amplitude` (scalar: stays one uniform line source) |
| `--pump` | `source_pump` | key of the pump source |
| `--snap-interval` | `None` | override `pop_monitor.snap_interval` |

## What it does

Overrides passed to `simplesim.Simulation(design, backend, precision="fp64", suffix, overrides)`:

```python
ov = {source: {"amplitude": [0.0, 0.0]}}           # always
ov[pump] = {"amplitude": pump_amp}                 # with --pump-amp
ov["pop_monitor"] = {"snap_interval": snap}        # with --snap-interval
```

Then `register()` of the `symbols` source, `sim.relax()`, `sim.run()`, `sim.plot()`.

Population snapshots follow the design's `pop_monitor` (the docstring: every 2 time units for `block_iso_gain/02`), so this run writes whole-cell E + N snapshots. The dataset generators force `snap_interval=0` instead (see [`open_reservoir`](../data_gen/gen_common.md#open_reservoir)).

## Gotchas

- The silenced amplitude is the **two-element** list `[0.0, 0.0]`, which makes the silenced source two strips. For a design whose signal is one strip or four strips, the zero source has a different strip layout than the normal run (no effect on the fields, since the amplitude is zero).
- `--snap-interval`: the whole-cell dump grows linearly with `run_until`; the help text estimates ~6 GB for 470 t.u. at interval 2.
- The pop-monitor key is hard-coded as `pop_monitor`.

Launcher for smaug: [`_pumponly_smaug.sh`](launchers.md#_pumponly_smaugsh).
