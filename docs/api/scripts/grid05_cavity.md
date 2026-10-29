# `grid05_cavity`

`scripts/grid05_cavity.py` — pump × mirror-reflectivity grid on
`data/lasing_testing/05_adding_mirror`, to find the cavity's operating point.

For each `(pump, R)` the design JSON is copied to
`05_adding_mirror/grid/p<pump>_R<R>/simulation_data.json` with both mirrors set
to `R` and `source_pump.amplitude` replaced; `R = none` removes `mirror_1` and
`mirror_2` (and from `object_order`) — the no-cavity baseline at that pump,
needed for enhancement = cavity / no-cavity. `run_until` is raised to
`RUN_UNTIL = 200` (design default 100) so the ring-down is cut less; the
docstring says the photon lifetime at R ≈ 0.9 is several hundred time units, so
the top of the grid is a lower bound. Each variant is a full design folder
because the overrides mechanism only patches dict-valued JSON keys.

## Command line

```bash
python scripts/grid05_cavity.py --combos p200_Rnone,p200_R0.5    # worker
python scripts/grid05_cavity.py --report                         # summary
```

| flag | default | meaning |
|---|---|---|
| `--combos` | `None` | comma list `p<pump>_R<R or none>` to run |
| `--report` | off | print the summary table instead of running |

**Worker:** for each combo, if `simulation_gpumeep/monitor_2.npz` exists it is
skipped; else `run._ensure_simplesim()` and
`simplesim.Simulation(dst, backend="gpumeep").run(empty=False)` (no relax step
is called).

**Report:** for every `grid/<tag>`: $P=\sum\lvert E_y\rvert^2$ of
`monitor_2.npz`, enhancement $P/P_\text{none}$ at the same pump, and "vs passive"
$=\text{enhancement}/(1-R_a)^2$ with $R_a$ the reflectivity actually achieved by
the quantized Bragg stack, from SimpleSim's private
`simplesim.mirror._n_layers_for_reflectivity(R, 1.46, 2.4)` and
`_achieved_reflectivity(n, 1.46, 2.4)`.

## Functions

| function | signature | what it does |
|---|---|---|
| `make_variant` | `make_variant(pump: float, R) -> (tag, dst)` | writes the variant JSON (overwrites it each call) |
| `run_combo` | `run_combo(spec: str)` | parses `p<pump>_R<R>`, makes the variant, runs it unless done |
| `report` | `report()` | prints the table |
| `main` | `main()` | CLI |

!!! warning
    `make_variant` sets `dft_t_end = 2 × RUN_UNTIL = 400`, beyond
    `run_until = 200`. How SimpleSim treats a DFT end after the run end is not
    checked here (memory: a `dft_t_end` **below** `run_until` silently ends the
    run early).
