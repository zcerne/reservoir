# `analysis_T/class_cavity_T.py`

An analytical **Fabry–Pérot cavity model** built on a precomputed LC transfer matrix. Input data are encoded on a phase SLM inside the cavity; the source is a fixed uniform illumination.

```
source → t₁·mirror_1 → LC reservoir → SLM(D) → r₂·mirror_2 → detector
                 ↑______ LC backward ______ SLM(D) ______________|
```

Model (module docstring):

$$M_\text{rt} = r^2\, T^{\mathsf T} \operatorname{diag}\!\big(e^{2i\phi_\text{pixel}}\big)\, T,\qquad
E_\text{cav} = (I - M_\text{rt})^{-1}\, t\,\mathbf 1,\qquad
E_\text{out} = t\, e^{i\phi_\text{pixel}} \odot (T E_\text{cav}),\qquad I_\text{out} = |E_\text{out}|^2,$$

with $T$ = `T_Ey` of shape $(N_y, N_\text{strips})$, the backward pass taken as $T^{\mathsf T}$ (Lorentz reciprocity for a symmetric $\varepsilon$ tensor), $r = \sqrt{1 - T_m}$, $t = \sqrt{T_m}$ from the mirror transmission $T_m$. The round trip is $N_\text{strips}\times N_\text{strips}$ (strip-level resonance); the output is pixel-resolved ($N_y$). Using per-pixel phases instead of strip-averaged ones keeps phase information; the docstring reports $M_\text{rt}$ eigenvalues around 0.5 with this choice.

!!! warning "The T-matrix builder is gone"
    The model needs `<lc_path>/simulation_T/T_matrix.npz`. The prerequisite in the docstring, `python class_simulation_T.py --path <lc_path> --build-T`, and the `build_T_LC` method below run `class_simulation_T.py`, which was removed on 2026-07-28 (commit `4d17990`); `build_T_LC` also looks for it next to this file (`analysis_T/`). Existing T-matrices (e.g. `data/mirrors/...`, `data/source_mnist/simulation_T/`) still work with `apply_cavity`. `compare_to_meep` reads `<cavity>/simulation/monitor_2.npz`, the pre-SimpleSim layout.

## CLI

| flag | default | meaning |
|---|---|---|
| `--lc-path` | `None` | folder with `simulation_T/T_matrix.npz`; required unless `--build-T-LC` / `--setup-lc-only` |
| `--cavity-path` | `--lc-path` | folder with the cavity `simulation_data.json` |
| `--slm-values` | `1 0 1 0` | SLM area values in [0, 1] (0 → phase 0, 1 → π) |
| `--compare` | off | compare the model to MEEP `monitor_2` and save a figure |
| `--build-T-LC` | off | build the LC-only T-matrix (MEEP basis runs) and exit |
| `--setup-lc-only` | off | create the `lc_only/` folder only (JSON + symlink), no MEEP |
| `--n-procs` | `16` | MPI processes for `--build-T-LC` |

```bash
python analysis_T/class_cavity_T.py --lc-path data/mirrors --slm-values 1 0 1 0
python analysis_T/class_cavity_T.py --lc-path data/mirrors --slm-values 0.5 0 0.5 0 --compare
```

Prints `N_y`, `N_strips`, the mirror `r`, `t`, the strip phases and min/max/sum of `I_out`.

## Classes

### `CavityT`

```python
CavityT(lc_path: str | Path, cavity_path: str | Path | None = None)
```

| parameter | meaning |
|---|---|
| `lc_path` | folder with `simulation_T/T_matrix.npz` and a `simulation_data.json` |
| `cavity_path` | folder with the cavity JSON (mirrors, SLM); default `lc_path` |

Loads both JSONs, the T-matrix, the SLM area count and the mirror parameters.

| attribute | meaning |
|---|---|
| `T_Ey` | $(N_y, N_\text{strips})$ complex, divided by `run_until` if the file says it was not built in CW mode |
| `N_y`, `N_strips` | shape of `T_Ey` |
| `n_areas` | `number_of_areas` of the first `class: "slm"` object in `object_order`, else `N_strips` (else 4) |
| `r`, `t` | from the first `class: "mirror"` object's `transmission` (default 0.5); $\sqrt{0.5}$ each if no mirror |

#### `apply_cavity`

```python
ct.apply_cavity(area_values) -> tuple[np.ndarray, np.ndarray]
```

| parameter | meaning |
|---|---|
| `area_values` | list of `N_strips` floats in [0, 1]; clipped; value·π is the SLM phase |

Returns `E_out` (N_y,) complex and `I_out` (N_y,) float, per the model above.

#### `batch_apply`

```python
ct.batch_apply(all_area_values) -> np.ndarray
```

`(n_samples, N_strips)` → `I_out` stacked, `(n_samples, N_y)`.

#### `build_T_LC`

```python
ct.build_T_LC(n_procs: int = 16, lc_only_path=None) -> None
```

Creates the LC-only folder ([`_setup_lc_only_folder`](#_setup_lc_only_folder)), runs `mpirun -np n_procs python class_simulation_T.py --path <lc_only> --build-T` (it creates `lc_only/simulation_T/` and computes a `build_T.log` path that is never written; the subprocess prints to the terminal), raises `RuntimeError` on failure, then reloads the T-matrix from `lc_only`. Broken on this branch (see the warning).

#### `compare_to_meep`

```python
ct.compare_to_meep(area_values, sim_dir=None) -> float
```

Loads `Ey[0]` of `<sim_dir or cavity/simulation>/monitor_2.npz`, scales the MEEP intensity by the ratio of RMS amplitudes, returns the Pearson correlation of the two intensity profiles, and saves `<cavity>/figures/cavity_T_vs_meep.png` (profiles + scatter).

## Internal helpers

| name | one line |
|---|---|
| `_load_T_matrix()` | reads `simulation_T/T_matrix.npz`, applies the `run_until` normalisation, sets `T_Ey`, `N_y`, `N_strips`; `FileNotFoundError` if missing |
| `_load_slm_config()` | sets `n_areas` from the first SLM object |
| `_load_mirror_params()` | sets `r`, `t` from the first mirror's `transmission` |
| `_strip_phases(area_values)` | clip to [0, 1] × π per strip |
| `_pixel_phases(area_values)` | per-pixel phase array: strip $i$ covers rows `edges[i]:edges[i+1]` of `round(linspace(0, N_y, N_strips+1))` |
| <a id="_setup_lc_only_folder"></a>`_setup_lc_only_folder(lc_only_path=None)` | writes `<cavity>/lc_only/simulation_data.json` with every `mirror` and `slm` object removed, the first source's amplitude set to `[1.0]*n_areas`, `use_cw: true`, `cw_init_time` (default 200); symlinks `<cavity>/simulation/lc_fields.npz` into `lc_only/simulation/` (`FileNotFoundError` if absent); returns the folder |

## Gotchas

- The strip-to-pixel assignment for the SLM assumes the strips tile the detector rows evenly; it does not use the actual source-strip geometry.
- The `mirror` JSON class and the `transmission` key belong to the removed engine. SimpleSim's mirror object uses keys such as `n1`, `n2`, `lam`, `reflectivity` (see the `mem_*` designs); `_load_mirror_params` then falls back to `transmission` 0.5.
