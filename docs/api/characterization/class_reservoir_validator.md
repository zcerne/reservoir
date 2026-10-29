# `class_reservoir_validator`

`characterization/class_reservoir_validator.py` defines `Validator`, the
orchestrator that runs the whole characterization suite on **one reservoir
design folder**. It loads the generated datasets from `<design>/datasets/`,
calls the MODES modules ([`m1`](m1_best_linear_approx.md),
[`m2`](m2_covariance_PCA.md), [`m3`](m3_sum_rule_and_mixing.md)) and the
NONLINEARITY modules ([`n1`](n1_superposition.md) … [`n7`](n7_dimention_expansion.md)),
caches every result in `<design>/stats_data/`, and prints a combined report.

The plotting front end [`plotting.plot_main.PlotMain`](../plotting/plot_main.md)
wraps a `Validator`; [`plot_characteristics.py`](plot_characteristics.md) is a
thin CLI around `PlotMain`. The metrics are defined in
[Theory → Characterization metrics](../../theory/characterization.md); the
workflow is in [User guide → Characterizing a reservoir](../../user-guide/characterization.md).

**Dataset → method map** (datasets are written by the generators in
[`data_gen/`](../data_gen/generate_ipc_data.md)):

| dataset | used by | result keys (complex outputs) | result keys (real outputs) | cache file |
|---|---|---|---|---|
| `ipc.npz` (preferred) or `superposition.npz` | [`modes`](#modes) | `m1_bla`, `m2_pca`, `m3_sum`, `m3_mix` | same | `modes.npz` |
| `superposition.npz` | [`superposition`](#superposition) | `n1_field`, `n1_intensity` | same | `n1.npz` |
| `ipc.npz` | [`linear_residual`](#linear_residual) | `n2_field`, `n2_intensity` | `n2` | `n2_field.npz` / `n2.npz` |
| `amp_sweep.npz` | [`amplitude`](#amplitude) | `n3_field`, `n3_intensity` | same | `n3.npz` |
| `harmonics.npz` | [`harmonics`](#harmonics) | `n4_field`, `n4_intensity` | same | `n4.npz` |
| `ipc.npz` | [`volterra`](#volterra) | `n5_field`, `n5_intensity` | `n5` | `n5_field.npz` / `n5.npz` |
| `ipc.npz` | [`dambre`](#dambre) | `n6_field`, `n6_intensity` | `n6` | `n6.npz` |
| `ipc.npz` | [`dimension_expansion`](#dimension_expansion) | `n7_field`, `n7_intensity` | `n7` | `n7_field.npz` / `n7.npz` |

"Field" means the stored complex output is analysed as is; "intensity" means
the same data squared to $|E|^2$ on the fly by [`_to_intensity`](#internal-helpers).
`n1`, `n3` and `n4` always store both keys, but `_to_intensity` squares only
complex arrays, so for real outputs (NN references) the "intensity" view is an
unchanged copy of the "field" view (the cached `05_linearNN` values are
identical in both).

!!! note "Why two views"
    Datasets store the raw complex field (project rule: no $|E|^2$ at
    generation time). The field view shows what the medium itself does; the
    intensity view shows what a square-law detector sees. They carry opposite
    parities: $|E|^2$ is even in the drive and annihilates odd targets, the
    field of a passive or saturable-gain medium is odd and annihilates even
    ones (see [Why only odd orders](../../theory/characterization.md#parity-why-only-odd-orders)).

## Classes

### `Validator`

```python
Validator(reservoir_path, component=None, max_order=6, rel_thresh=1e-9, suffix="")
```

| name | type | default | meaning |
|---|---|---|---|
| `reservoir_path` | str | — | Design folder (repo-relative or absolute). Its `datasets/` is searched first, then the mirrors (see [Dataset location](#dataset-location)). |
| `component` | str or `None` | `None` | Polarization slice, one name (`"Ey"`) or a comma list (`"Ex,Ey"`). Applied by [`_slice_component`](#internal-helpers) to `outputs`, `out1`, `out2`, `out_combo` of every dataset that has a `components` key. `None` uses every stored component. |
| `max_order` | int | `6` | Passed to [`harmonic_specter`](n4_harmonics_distortion.md#harmonic_specter): highest order $\sum_k\lvert a_k\rvert$ a bin is attributed to. |
| `rel_thresh` | float | `1e-9` | Passed to `harmonic_specter`: bins below this fraction of total power count as zero. |
| `suffix` | str | `""` | Dataset variant: every dataset name `stem.npz` is looked up as `stem<suffix>.npz` (e.g. `"_a10"` → `harmonics_a10.npz`, `ipc_a10.npz`), and caches are kept per suffix. |

**Attributes** set by the constructor:

| attribute | meaning |
|---|---|
| `path` | `reservoir_path` as given. |
| `component`, `max_order`, `rel_thresh`, `suffix` | the arguments (`max_order` cast to `int`, `rel_thresh` to `float`, `suffix` to `str`). |
| `comp_tag` | filename tag of the polarization slice: `""` for `None`, `"_ExEy"` for `"Ex,Ey"`. Appended to cache names. |
| `datasets` | the primary datasets directory, from [`_resolve_datasets`](#internal-helpers). |
| `stats_dir` | `<reservoir_path>/stats_data` (always local, never a mirror). |
| `results` | dict filled by the analysis methods (keys in the table above). |

**Class attributes:**

| name | value | meaning |
|---|---|---|
| `DATA_ROOTS` | `("~/Orion/resevoir", "~/Nextcloud/Doktorski/Projects/Reservoir/gitcode", "~/resevoir", "~/Lips/resevoir")` | repo roots searched for a mirror of the design. Overridden by the env var `RESERVOIR_DATA_ROOTS` (`os.pathsep`-separated). |
| `FLAT_DATA_ROOTS` | `("~/Lips_project/reservoir_runs",)` | roots where designs sit flat by name (`<root>/<design>`). |
| `STATS_SOURCE` | `{"modes": ("ipc.npz", "superposition.npz"), "n1": "superposition.npz", "n2": "ipc.npz", "n3": "amp_sweep.npz", "n4": "harmonics.npz", "n5": "ipc.npz", "n6": "ipc.npz", "n7": "ipc.npz"}` | the dataset each cache is fingerprinted against; a tuple means the first one that exists (the order `modes()` loads them). |
| `refresh` | `False` | `True`: `_load_stats` ignores every cache this instance would read, so the methods recompute and overwrite them (other suffix/component variants untouched). Set by `plot_main --skip-cached`. |

#### `modes`

```python
v.modes() -> dict | None
```

MODES / capacity analysis. Builds the linear input→output operator from

1. `ipc.npz` (`inputs`, `outputs`) when it exists and has `outputs` (complex
   field for optical reservoirs, real state for NN references), otherwise
2. `superposition.npz`: `inputs = concat(E1, E2)`, `outputs = concat(out1, out2)`.

Then runs `m1.best_linear_approx(..., test_frac=0.3)`,
`m2.covariance_pca(...)`, `m3.sum_rule(G)` and `m3.mixing(G, s, Vh)`.
Stores `results["m1_bla"]`, `["m2_pca"]`, `["m3_sum"]`, `["m3_mix"]` and
saves them to `stats_data/modes<suffix><comp_tag>.npz`.

Returns the `m1_bla` dict, or `None` when neither dataset exists. A valid cache
is loaded instead of recomputing (all four keys restored).

The cache is fingerprinted against `ipc.npz` when it exists, else
`superposition.npz` (before commit `95fc2db` always against
`superposition.npz`, so a regenerated `ipc.npz` replayed the old MODES; such
caches recompute once).

#### `superposition`

```python
v.superposition() -> dict | None
```

Runs [`n1.super_position_test`](n1_superposition.md#super_position_test) on
`superposition.npz` twice: on the stored outputs (`n1_field`) and on
`out1`, `out2`, `out_combo` squared (`n1_intensity`). Cache `n1.npz`.
Returns `n1_intensity`.

#### `linear_residual`

```python
v.linear_residual() -> dict | None
```

Runs [`n2.linear_residual`](n2_linear_residual.md#linear_residual) (default
`test_frac=0.3`, `n_repeats=5`) on `ipc.npz`. Complex outputs: `n2_field` and
`n2_intensity`, cache `n2_field.npz`, returns `n2_intensity`. Real outputs:
`n2`, cache `n2.npz`, returns `n2`.

#### `amplitude`

```python
v.amplitude() -> dict | None
```

Runs [`n3.amplitude_dependance`](n3_amplitude_dependant.md#amplitude_dependance)
(defaults `ref="min"`, `norm_by_scale=False`) on `amp_sweep.npz`, field and
squared. Cache `n3.npz`. Returns `n3_intensity`.

#### `harmonics`

```python
v.harmonics() -> dict | None
```

Runs [`n4.harmonic_specter`](n4_harmonics_distortion.md#harmonic_specter)
with `max_order=self.max_order`, `rel_thresh=self.rel_thresh` on
`harmonics.npz`, field and squared. Cache `n4.npz` (its fingerprint also
includes `max_order` and `rel_thresh`). Returns `n4_intensity`.

#### `volterra`

```python
v.volterra() -> dict | None
```

Runs [`n5.volterra_series`](n5_voltera_series.md#volterra_series) with
`degree=2` (hard-coded) on `ipc.npz`. Complex: `n5_field`, `n5_intensity`
(cache `n5_field.npz`); real: `n5` (cache `n5.npz`).

#### `dambre`

```python
v.dambre() -> dict | None
```

Information processing capacity. For complex outputs it scores **both**
`n6_field` (raw field) and `n6_intensity` ($|E|^2$); for real outputs `n6`.
Each variant is first reduced by [`_reduce_state`](#_reduce_state), then
passed to [`n6.dambre_ipc`](n6_dambre.md#dambre_ipc) with `max_degree=3`
(hard-coded) and `max_features` equal to the reduced channel count (so
`dambre_ipc` does not subsample the PCA scores a second time). Cache
`n6.npz`; a cached file is used only if it holds every expected key.
Returns `n6_intensity` (complex) or `n6` (real).

!!! warning "IPC totals depend on `max_degree` and the channel count"
    `max_degree=3` here; [`scripts/ipc_dambre.py`](../scripts/ipc_dambre.md)
    defaults to 5 and the plotting scripts `plot_ipc_by_drive.py` use 5. The
    channel count `k` is chosen per dataset by `_reduce_state`. Two IPC totals
    are only comparable at equal `k` **and** equal `max_degree`
    (memory note `feedback_ipc_totals_need_matched_budget`: same data gave
    19.05 at degree 3 and 25.60 at degree 5).

#### `_reduce_state`

```python
Validator._reduce_state(di, label="") -> dict      # staticmethod
```

PCA-reduces the state before IPC so the readout fit is well determined.
With `X = outputs` reshaped to `(M, F)`:

1. `k = min(F, max(4, M // 10))`. If `F <= k` the dict is returned unchanged.
2. Centre `X`, take its SVD, count the numerical rank
   `rank = #{S/S[0] > 1e-8}`.
3. `k = min(k, max(4, rank))` — never keep numerically-zero directions.
4. Return a copy with `outputs = Xc @ Vt[:k].conj().T`, the `(M, k)` leading
   PCA scores, and print `"[validator] dambre<label>: PCA-reduced state F→k …"`.

The comments record why: reducing to `M/4` and letting `dambre_ipc`
sub-sample evenly dropped leading components (03b degree-1 capacity fell
2.00 → 0.76); keeping round-off directions of a provably linear map
(dye-free `02_2D_Q_tensor`, singular values 0.669 → 2.5e-15 after the 4th)
reported degree-3 capacity 11.83, truncating at the rank cliff gave 0.19
(commit `66cb21c`, 2026-08-03).

#### `dimension_expansion`

```python
v.dimension_expansion() -> dict | None
```

Runs [`n7.dimension_expansion`](n7_dimention_expansion.md#dimension_expansion)
on `ipc.npz`. Complex: `n7_field`, `n7_intensity` (cache `n7_field.npz`);
real: `n7` (cache `n7.npz`).

#### `run_all`

```python
v.run_all() -> dict
```

Calls `modes`, `superposition`, `linear_residual`, `amplitude`, `harmonics`,
`volterra`, `dambre`, `dimension_expansion` in that order. A step that
returns `None` prints `"[validator] <step>: dataset missing — skipped"`; a
step that raises prints `"[validator] <step> FAILED: <error>"` and the loop
continues. Returns `self.results`.

#### `report`

```python
v.report() -> str
```

One text block: a header line, then `[MODES m1_bla]`, `[MODES m2_pca]`,
`[MODES m3]` and one section per present key among `n1_field`,
`n1_intensity`, `n2`, `n2_field`, `n2_intensity`, `n3_*`, `n4_*`, `n5*`,
`n6`, `n6_field`, `n6_intensity`, `n7*`, each formatted by that module's
`report()` (the two complex-state IPC keys were missing before `95fc2db`).

### Dataset location

Datasets are gitignored, so the Nextcloud checkout usually holds only
`simulation_data.json`. The Validator therefore resolves data **per file**
across mirrors:

1. `<reservoir_path>/datasets/` if it contains any `*.npz` or `*.npz.parts`.
2. For every root in `RESERVOIR_DATA_ROOTS` (or `DATA_ROOTS`): when the path
   contains a `data` segment, the same `data/<group>/<design>` under that root.
3. For every root in `FLAT_DATA_ROOTS`: `<root>/<design name>`.

`_dataset_path` applies `suffix`, tries the primary directory, then each mirror,
and prints `"[validator] <name> ← <dir>"` when it falls back. Every
filesystem probe runs under [`_guard`](#internal-helpers) with a 2 s
`SIGALRM` deadline, because stale sshfs mounts (Orion, lips) block a `stat`
forever.

### Stats cache

`_save_stats(name, **results)` writes `stats_data/<name><suffix><comp_tag>.npz`
with every non-`None` value plus `_src_fp`, a fingerprint
`"<realpath>|<size>|<int mtime>"` of the source dataset, extended by
`|comp=<component>` when a slice is set and `|mo=<max_order>|rt=<rel_thresh>`
for `n4`. `_load_stats` unwraps 0-d object arrays with `.item()` and returns
`None` (recompute, with a printed reason) when the stored fingerprint differs
from the current one or is missing while the current one is not. A cache with
no fingerprint (written before `6ee0136`) whose dataset cannot be found is
replayed with a printed `UNCHECKED` warning naming the file.

!!! note "Some methods need the dataset even with a valid cache"
    `modes`, `superposition`, `amplitude` and `harmonics` check the cache
    first. `linear_residual`, `volterra`, `dambre` and `dimension_expansion`
    load `ipc.npz` first (to know whether it is complex) and return `None`
    when it is missing, even if `stats_data/` holds their results.

## Internal helpers

| name | what it does |
|---|---|
| `_guard(fn, default, timeout=2.0)` | static; runs `fn()` under a `SIGALRM` timer, returns `default` on `TimeoutError`/`OSError`; runs unguarded where `SIGALRM` is unavailable (threads, non-POSIX). |
| `_has_data(d)` | class; `True` if `d` is a directory containing `*.npz` or `*.npz.parts` (a `.gitkeep`-only skeleton does not count). |
| `_mirror_candidates(reservoir_path)` | class; list of mirror design directories (see above). |
| `_resolve_datasets(reservoir_path)` | class; primary datasets directory; falls back to the local path so "missing" messages stay clear. |
| `_dataset_path(name)` | per-file lookup with `suffix` applied. |
| `_load(name)` | `dict(np.load(path, allow_pickle=True))` then `_slice_component`, or `None`. |
| `_slice_component(d)` | keeps only the requested polarization blocks of `outputs`, `out1`, `out2`, `out_combo` (last axis split into `len(components)` equal blocks) and rewrites `components`. No-op when `component` is `None`, the dataset has no `components` key, none of the requested names exist, fewer than 2 components are stored, or all are requested. |
| `_source_fp(name)` | fingerprint string described above (`""` when the dataset is not found). |
| `_load_stats(name)` / `_save_stats(name, **kw)` | cache read/write described above. |
| `_to_intensity(d, keys)` | static; copy of `d` with each complex array in `keys` replaced by `np.abs(x)**2`. |

## Command line

```bash
python characterization/class_reservoir_validator.py --path <design dir>
```

| flag | default | meaning |
|---|---|---|
| `--path` | required | design folder that has (or mirrors) `datasets/` |

The CLI constructs `Validator(path)` with all defaults (no component slice,
no suffix), runs `run_all()` and prints `report()`. For `--component`,
`--max-order`, `--rel-thresh`, `--suffix` and `--skip-cached` use
[`plotting/plot_main.py`](../plotting/plot_main.md), which forwards them.

## Example

```python
import sys
sys.path.insert(0, "characterization")
from class_reservoir_validator import Validator

v = Validator("data/lasing_testing/04_LC_4src", component="Ex,Ey")
v.run_all()                       # prints dataset fallbacks, PCA reduction, skips
print(v.report())
ipc = v.results.get("n6_field")   # complex data: n6_field / n6_intensity
print(ipc["ipc_by_degree"], ipc["f_used"], ipc["threshold"])
```

Outputs: `data/lasing_testing/04_LC_4src/stats_data/{modes,n1,n2_field,n3,n4,n5_field,n6,n7_field}_ExEy.npz`
(only for the datasets that exist).

## Recorded results

Cached `stats_data/` values in the Nextcloud checkout (read with numpy for this
page; produced by older code versions — `n6` predates the per-variant field/intensity
split and the rank-cliff fix, so its keys differ from the current code):

| design | m1 rank / $n_\text{eff}$ / cond | n2 field / intensity $1-R^2$ | n6 IPC (by degree) | n7 field / intensity PR |
|---|---|---|---|---|
| `01_2D_director` | 4 / 3.977 / 1.09 | 0.0 / 2.24 | 13.57 (deg2 10.00, deg3 3.57) | 3.87 / 5.72 |
| `02_2D_Q_tensor` | 4 / 3.826 / 1.35 | 0.0 / 2.21 | 12.11 (deg2 10.00, deg3 2.11) | 3.69 / 4.21 |
| `05_linearNN` | 4 / 3.296 / 1.94 | 0.238 (real) | 4.00 (deg1 4.00) | 3.23 |
| `06_nonlinearNN` | 4 / 2.400 / 2.87 | 11.83 (real) | 30.63 (deg1 4.00, deg2 8.61, deg3 18.02) | 2.91 |

Commit `7cb805b` records the 01_2D_director IPC (13.6, degrees {2: 10, 3: 3.6})
as the first non-zero IPC after PCA reduction was added.
