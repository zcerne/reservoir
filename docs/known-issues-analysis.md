# Known issues (analysis code)

These problems in `characterization/`, `scripts/`, `diagnostics/` and the root
`svd_test.py` / `lsqv_test.py` were found while this documentation was written
(2026-10-28), **by reading the code only**. The items under
[Fixed on 2026-10-29](#fixed-on-2026-10-29) were confirmed in the code and
fixed; the rest are still unverified. The API pages mark the same spots with
warnings. Line numbers refer to the checkout at commit `7d847aa`.

## Does not run

| where | issue | likely fix |
|---|---|---|
| `characterization/compare_director_vs_qtensor.py`, `cmp_dq_v2.py` | Byte-identical duplicates; both write the same `director_vs_qtensor.png`. They need `cmp_*_2d/simulation_T/T_matrix.npz`, produced by the removed `class_simulation_T` pipeline. | delete one |
| `diagnostics/*` except the two `calibrate_*` and `test.py` | Import `ladder.ladder` (moved to GPUmeep, `1bf5189`) and `class_simulation`, `class_simulation_gpu`, `class_reservoir` (removed in `4d17990`); root hard-coded to `/home/cernez/resevoir`. Since `dbadc19` they raise an explicit `ImportError` at the top. | archive, or port to `simplesim` |
| `diagnostics/diag_epsinv.py:27` | `range(int(rx0+cx/2)/1, …)` passes floats to `range` (`TypeError`), and the bounds are µm positions, not cell indices. | `int((rx0+cx/2)/dx)` |
| `scripts/run_voltage_reservoir.py` | Imports `class_voltage_reservoir` and calls `class_simulation.py`, both removed in `4d17990` (explicit `ImportError` since `dbadc19`). Its docstring example `--voltages 1,-1,2,-2` is not JSON. | retire |
| `scripts/run_on_runpod.py:74,54,191` | `repo_root` is `scripts/` since the file moved there (wrong `--data` base, only `scripts/*.py` uploaded); default `--script class_simulation.py` no longer exists; passes `--lc-only`/`--empty-only`, which `run.py` does not accept; `SIMPLESIM_PATH` not set. Explicit `ImportError` since `dbadc19`. | update or retire |
| `scripts/slurm_sweep64_03c_assemble_lips.sh:15` | Runs on the x86 `F5` partition with the aarch64 `opt` python; per the other lips scripts' own notes that is "Exec format error" (inference). | use `/project/cerneziga/mamba_x86/envs/pmp/bin/python` |
| `scripts/_overnight_lib.sh:16` | `chosen_amps.txt` is not in the repo; `overnight_smaug1.sh` waits for it forever. | document or default |

## Results that can mislead

| where | issue |
|---|---|
| `Validator.linear_residual`, `volterra`, `dambre`, `dimension_expansion` | Load `ipc.npz` before checking the cache and return `None` without it, while `modes`, `superposition`, `amplitude`, `harmonics` replay caches without data — inconsistent behaviour on a machine that has only `stats_data/`. |
| `m1`, `n1`, `n2`, `n3` | No intercept: affine maps (NN with bias, DC operating point, biased drive $70+40u$) read as nonlinear. Cached `05_linearNN` (identity activation): n1 violation 0.447, n2 $1-R^2$ 0.238, n3 drift 0.828. n5, n6 and n7 include a constant. |
| IPC comparability | `Validator.dambre` hard-codes `max_degree=3` (`:452`), `ipc_dambre.py` defaults to 5, `plot_ipc_by_drive.py` uses 5; the Validator also picks the channel count per dataset. Totals from different paths are not comparable (memory `feedback_ipc_totals_need_matched_budget`). `campaign_report.py` calls `dambre_ipc` on the raw state without the Validator's PCA reduction, a third convention. |
| `n6_dambre.py:109` | `bound` is the complex rank of the state, labelled "ceiling = rank(X)", while complex channels act as two real regressors (the floor at `:66` already counts them so); totals can exceed `bound` (inference). |
| `n4_harmonics_distortion.py:130–131` | THD is $\sqrt{P_h/P_f}$ (amplitude ratio), IMD is $P_{im}/P_f$ (power ratio) — mixed conventions under similar names. |
| `ipc_dambre.py:57,82` | Hard-codes 4 inputs and a 200-probe validation split independent of `--test`; `--npz` default on the `~/Lips` sshfs mount. |
| `random_sigmoid_reference.balance_probe`, `train_balance_scale_nn.main` | Standardize with full-dataset statistics before the train/test split (mild leakage). |
| `train_balance_scale_readout.py` | One fixed train/test split for all repeats; the reported std reflects only detector layouts. |
| n4 vault vs figure | `RC - How good is reservoir` §4b reports design-04 even orders and DC as 0, while the cached `04_adding_LC` figure shows DC ≈ 3e2 and order-2 bins at 1e-2–1e-1 (THD 3.59e-2 vs 3.57e-2) — probably a different dataset or component set; not reconciled here. |

## Stale comments and headers

| where | issue |
|---|---|
| `scripts/slurm_lips_cpu.sh:6,30,112` | Requests `--ntasks-per-node=128` but the comment argues for 64 physical-core ranks, and `NP=${SLURM_NTASKS:-64}`; with 128 tasks allocated, 128 ranks run (inference). |
| `scripts/slurm_lips_array.sh:27–29` | Suggests `--partition=grace`, against the F5/F5-gpu-only rule; "NEVER EXECUTED ON A LIPS GPU" is outdated by later scripts. |
| `scripts/slurm_sigmod01_lips.sh:3` vs `:43` | Header says 3 amplitudes; the ladder has 10. |
| `scripts/slurm_sat4src_gpu_lips.sh:28` | "once all 5 finish" with a 6-level default ladder. |
| `characterization/i_sat_search.py:30–32` | Describes `steady_field_fdtd` and `--backend fdtd`; neither exists. Wavelength fixed at 1.064 µm, not a flag. |
| `class_reservoir_validator.py` module docstring | The CLI exposes only `--path`, while comments refer to `--max-order` (that flag is in `plotting/plot_main.py`). (The MODES dataset line was corrected in `95fc2db`.) |
| vault `RC - How good is reservoir` | Still names `a_best_linear_approx.py` / `c_covariance_PCA.py` and says methods C, E, F are "not yet coded" (they are n3, n5, n6). Not edited (vault notes are read-only for this work). |

## Minor

| where | issue |
|---|---|
| `scripts/grid05_cavity.py:35` | Sets `dft_t_end = 2·run_until`; how SimpleSim treats a DFT end after the run end is unchecked (a `dft_t_end` *below* `run_until` silently ends the run). |
| `scripts/plot_saturation_compare.py` | Normalizes by the first level's value; a missing first level makes the whole curve `nan`. |
| `scripts/campaign_report.py:143` | "pending (n/400 parts)" hard-codes 400. |
| `m3_sum_rule_and_mixing.py:80` | Divides by `N − 1`: a single-input operator raises `ZeroDivisionError`. |
| `n7_dimention_expansion.py:45` | `M = Y.shape[1]` and the SVD assume 2-D outputs; other modules flatten. |
| `m2_covariance_PCA.report` | Prints the threshold as a fixed 1 % regardless of `thresh`. |
| `svd_test.py:55` | `r2()` prints `w.shape` on every call. |
| `lsqv_test.py` | Unseeded noise, blocking `plt.show()`, no assertion. |
| `train_balance_scale_readout.features` | `shape` argument unused. |
| `calibrate_area_source.py` | `probe_x` defined, unused. |

## Fixed on 2026-10-29

Confirmed in the code, fixed, and checked on synthetic data in a scratch directory (no stored dataset or cache was rewritten).

| where | issue | fix | commit |
|---|---|---|---|
| `plot_all_results.py`, `run_three_reservoirs.py` | `from c_covariance_PCA import …` (`ModuleNotFoundError`) | import from `m2_covariance_PCA` | `95fc2db` |
| `Validator.report()`, `plot_characteristics.py` | `n6_field` / `n6_intensity` never printed | both printed (with `n6` for real states) | `95fc2db` |
| `Validator.STATS_SOURCE["modes"]` | MODES cache fingerprinted on `superposition.npz` while computed from `ipc.npz` | fingerprint on the first of `ipc.npz`, `superposition.npz` that exists; existing `modes` caches built from `ipc.npz` recompute once | `95fc2db` |
| `Validator._load_stats` | a pre-`6ee0136` cache (no `_src_fp`) replayed silently when its dataset is absent (all 91 caches under `data/reservoir_clasifications/*/stats_data` in the Nextcloud checkout) | still replayed, with an `UNCHECKED` warning naming the file | `95fc2db` |
| `plot_characteristics.py` | could not import `plotting/plot_main.py` (`ModuleNotFoundError: plot_function_n1_superposition`); found while testing | `plot_main` puts `plotting/` on `sys.path` itself | `e4b5a0f` |
| `scripts/xor_linear_control.py`, `xor_signed_amp.py`, `xor3_signed.py` | input read from an old session's `/tmp` scratchpad | required `--npz`; also the component-major reshape (as `ipc_dambre.py`) | `7b2a62f` |
| `scripts/slurm_ipc_05d_span30110.sh`, `slurm_ipc_06_signed70_cpu.sh` | SUBMIT comment named the s110 script; banner said "05d span30-110" | comment and banner corrected | `7b2a62f` |
| legacy `diagnostics/*`, `run_voltage_reservoir.py`, `run_on_runpod.py` | bare import failures | explicit `ImportError` naming the removal commit (still not runnable) | `dbadc19` |

Left for a decision (methodology, numbers would change): the `m1`/`n1`/`n2`/`n3` fits without an intercept (see the table above).
