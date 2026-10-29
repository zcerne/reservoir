# Known issues (core pipeline)

Problems noticed while writing the documentation of the root scripts, `data_gen/`, `opt_2electrode/`, `analysis_T/` and the launchers. They come from reading the code and the stored files. The items under [Fixed on 2026-10-29](#fixed-on-2026-10-29) were confirmed in the code and fixed; **everything else is still unverified and unfixed.** Severity is a judgement: *high* = silently wrong data or results, *medium* = fails loudly or misleads, *low* = cosmetic.

## Removed engine (branch state)

On 2026-07-28 (commit `4d17990`, "Strip root to a bare focusProject-style SimpleSim wrapper") the reservoir-specific engine was deleted: `class_simulation.py`, `class_simulation_T.py`, `class_voltage_reservoir.py`, `class_lc_from_field.py`, `class_voltage_electrodes*.py`, `class_poisson_2d.py`, `class_reservoir*.py`, `class_mirror*.py`, `class_slm.py`, `electrostatics_jax.py`, `slurm*.sh`; `class_simulation_gpu.py` had been retired the day before (`5c7382a`). The commit message says the untouched directories "won't run until that functionality is deliberately rebuilt". Still importing removed modules:

| file | missing import | severity |
|---|---|---|
| `pump_on_off_gain.py`, `pump_on_off_gain_singleline.py` | `class_simulation_gpu.SimulationGPU` | medium |
| `simplesim_gain_test.py` | `class_simulation.ReservoirSimulation` | medium |
| `opt_2electrode/run_2electrode_*.py` (all 8) | `class_voltage_reservoir`, `class_simulation`; some also `electrostatics_jax`, `class_lc_from_field`, `near2far_2d` | medium |
| `data_gen/generate_iris_data.py`, `generate_wine_data.py`, `generate_synthetic_data.py` | run `data_gen/run_voltage_reservoir.py` (the file is in `scripts/`); default folders `data_gen/data/...`; the voltage engine itself is gone | medium |
| `analysis_T/class_cavity_T.py` (`build_T_LC`, docstring prerequisite) | `class_simulation_T.py` (looked up in `analysis_T/`) | medium |

Since `dbadc19` every script in this table except `class_cavity_T.py` raises an `ImportError` at its first line naming what it needs and the removal commit, instead of failing on a bare import or inside a subprocess. The modules were not resurrected and the scripts were not ported.

Consequences:

- **There is no T-matrix builder on this branch.** Stored `T_matrix.npz` files load; new ones cannot be built with the repo's code. `fun_training.py`'s error message still points to `sbatch slurm.sh <path> build-T-LC`.
- Several readers expect the pre-SimpleSim output path `<design>/simulation/monitor_2.npz` (SimpleSim writes `<design>/simulation_<backend>/monitor_2[_<suffix>].npz`): `data_gen/run_threshold_sweep.py` (after an `open_reservoir` forward, so it reads a missing or stale file), `analysis_T/compare_T_vs_meep.py`, `plot_tmatrix_vs_gpumeep*.py`, `CavityT.compare_to_meep`, all `opt_2electrode` scripts. Severity high for `run_threshold_sweep.py` (can read a stale file from another run), medium otherwise.

## Silent wrong data or results

7. **`opt_2electrode` histories.** Every script except `run_2electrode_discrete.py` starts its in-memory history empty, so a resumed run overwrites `opt_history.npz` with only its new evaluations (`data/twoelectrode/focus12/opt_history.npz` holds one entry). `best_I` stores the latest evaluation's profile, not the best. *Medium (lost provenance).*
8. **`data_gen/generate_nn_reference.py`**: `--activation relu` is accepted but `_act_fn` maps it to sigmoid in `build_forward` (only `--from_model` gets a real ReLU); for `tanh` the Iris-trained branch back-propagates with the sigmoid derivative $h(1-h)$ instead of $1-h^2$. *Medium for those two reference sets.*
9. **`fun_training.py`** normalises each detector pixel with min/max over **all** samples, test split included (mild test-statistics leak). *Low.*

## Fails loudly or misleads

10. `analysis_T/echo_energies.py`: the docstring example passes `--label-re`, which the parser does not define (argparse error). *Low.*
11. `generate_gr_data.py` calls `open_reservoir` without `drop_sensors`/`keep_sensors`; `--drop_sensors` and `--keep_sensors` are parsed and ignored. *Low.*
12. `generate_amplitude_sweep_data.py` forces `n_sources = 1` when not given; on a design with `sweep_sources` (all of the 05 family) `open_reservoir` then exits ("--n_sources cannot be combined with a design's sweep_sources"). Equal-drive sweeps of those designs went through `single_source_sweep.py` instead. *Medium.*
13. `run.py --signal-amp X` overrides `source_1.amplitude` with a scalar; for a design whose `source_1` has a list of strip amplitudes this turns the strips into one uniform source. `_run_pumponly.py` silences the source with the two-element list `[0.0, 0.0]` whatever the design's strip count. *Medium / low.*
14. `_gaintest_compare.py` uses `forward(E)` without the non-master guard; under MPI the other ranks fail on `None`. *Low (one-off script).*
15. The `--out_sensor` help text says "near2far map -> E2 last column"; `open_reservoir` returns the complex `EH` field (correctly). The `_gen_common` docstring still names `class_simulation.py` as the engine. *Low.*
16. `fun_training.create_T_matrix_dataset`: the docstring says `T_matrix_dataset.npz`, the code writes `T_matrix_dataset_<name>.npz`; for MNIST it would build a ~100 GB array. Nothing calls it. *Low.*
17. `generate_balance_scale_data.py` derives `sensor_shape` by a perfect-square test on the per-component length, which ignores how many wavelengths `--n2f_lam` selected. *Low.*
18. `generate_superposition_data._plan` scales the combination coefficient `a` by `scale/max(scale, 1)` but not `b`; for `--scale < 1` the two coefficients have different distributions (no comment explains it). *Low.*
19. `analysis_T/class_cavity_T._load_mirror_params` reads a mirror `transmission` key from the removed engine; SimpleSim mirrors use `reflectivity`, so the model falls back to $T_m = 0.5$ for current designs. *Medium if used on a SimpleSim cavity.*
20. `analysis_T/compare_T_vs_meep.py` and `save_T_prediction.py` do not divide the T-matrix by `run_until`, unlike `fun_training.py` and `class_cavity_T.py`. `compare_T_vs_meep.py` plots against `y = linspace(-10, 10)` whatever the monitor size. *Low (normalised comparison).*
21. `symbols_source.py` works only on MEEP, but the `mem_*` designs say `"solver": "gpumeep"`. Since `run.py` follows `solver` (`bfd2d81`), run them with `--backend meep`; otherwise they raise `NotImplementedError` (`open_reservoir` would fail the same way). *Low.*
22. `functions_boundaries.py` is imported by nothing in the repo (LCrelax has its own, different copy); `perlin_3d_boundaries` is Gaussian-smoothed noise, not Perlin; its CLI `--path` fails on 2D designs (two-element `sizes`). *Low.*
23. `_gen_common.open_reservoir.forward`: if none of the requested `components` is in the monitor file, `zeros` stays `None` and the output becomes an object array. *Low.*

Also low: `train_xor_ipc.py`'s default `--npz` is a hard-coded `/home/ziga/Lips/...` path (the component reshape of the old item 5 is fixed).

## Records and documentation mismatches

24. **05d run window.** The vault notes give 05d's production window as `run_until` 9000, DFT 6000–9000 (also in the figure title of `05d_ampsweep/figures/ampsweep05d_results.png`); the Nextcloud `05d_ampsweep/simulation_data.json` says 6000 and 3000–6000. One of the two copies is stale.
25. `data/NN_data/2_figures_mnist/stats.json` (test 0.5 / 1.0, 100 epochs) and its `accuracy.png` (a ~14-sample validation set) are not MNIST results; the MNIST models trained 30 epochs on 56 000 samples.
26. `opt_2electrode`: the scripts were moved into `opt_2electrode/` on 2026-07-15 (`ecfe8c0`), after the campaign; their `BASE` now resolves to `opt_2electrode/data/twoelectrode/<tag>`, not the repo-level `data/twoelectrode/<tag>` with the results. Docstring/code mismatches: `run_2electrode_focus*.py` describe a 10 µm guide and a sensor at the guide centre (code: 5 µm guide, sensor at its right edge; the `_anchored`/`_sym` copies keep "free LC BCs" and the box cost in the docstring); `run_2electrode_lcfill.py` maps $d = \text{GAP}(V_0/V - 1)$ in the docstring but uses $\max V$ in the code.
27. `run_threshold_sweep.py` saves `freqs`, which its docstring does not list; `svd_test.r2` prints `w.shape` (debug leftover).
28. Root launchers and the `opt_2electrode` launchers hard-code the Orion/smaug run tree (`$HOME/resevoir`, `/home/cernez/...`); `_overnight_watch.sh` hard-codes one campaign's part directories and targets.

## Fixed on 2026-10-29

Each item was confirmed in the code before the change; the checks ran on synthetic data in a scratch directory (no stored dataset was rewritten or re-analysed).

| was | issue | fix | commit |
|---|---|---|---|
| 1 | `run.py` ignored the JSON `"solver"` and ran MEEP without `--backend` (117 of 162 designs say `gpumeep`) | backend = `--backend`, else `RESERVOIR_SOLVER`, else `solver`, else `backend`, else `meep` (as `open_reservoir`); printed at start | `bfd2d81` |
| 2 | `generate_harmonics_data.py` passed the complex drive, which `forward` phase-encodes (MEEP) or refuses (GPUmeep) | `forward(E.real)`; MEEP harmonics sets made between `116486b` (2026-09-10) and this fix are phase-encoded, not real-cosine | `eb42228` |
| 3 | `memory_curve.py`: `u[widx - d]` wrapped for `d > washout` | windows start at `max(--washout, --max-delay)`; `--washout` defaults to `--max-delay`. The recorded `data/memory_testing/memory_curve.json` predates the fix and was **not** recomputed. The transit-delay point stays open; a synthetic check shows the edge taps alone make $m(d \pm 1)$ readable | `c0c1e7f` |
| 4 | `fun_training.py` `"structural"` silently fell back to linspace | reads the top-level `monitor_2` (`position.size`); `source_mnist` gives 282 × 360 = the 101 520 T rows, so 196 pixels become a 7 × 28 grid; any remaining fallback prints a warning. The stored `2_T_model_mnist` results used the linspace subset | `7b2a62f` |
| 5 | `train_xor_ipc.py` reshaped 3-component sets as one component | reshape `(M, n_comp, n_lam, n_y)` from the `components` key; same fix in `scripts/xor_*.py` and `scripts/ipc_dambre.py` | `7b2a62f` |
| 6 | `assemble_stream.py` wrote fixed metadata | `--components` required; `--offset`, `--encode`, `--out_sensor` flags (generator defaults); `readout` stays `"field"` | `7b2a62f` |
| table above | legacy scripts failed on a bare import | explicit `ImportError` naming the removal commit (still not runnable) | `dbadc19` |
