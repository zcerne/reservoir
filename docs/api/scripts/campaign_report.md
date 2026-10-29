# `campaign_report`

`scripts/campaign_report.py` — "morning report" for the 2026-07-28 overnight
nonlinearity/capacity campaign, 04 (LC) vs 03b (isotropic control). It analyses
every dataset that has assembled so far, on the **Ey component only** (the
signal polarization; Ez is the pump, Ex the other TE projection), and reports
missing datasets as pending.

## Command line

```bash
python scripts/campaign_report.py [--designs 04_adding_LC,03b_isotropic_ds]
```

| flag | default | meaning |
|---|---|---|
| `--designs` | `04_adding_LC,03b_isotropic_ds` | comma list of design names under `data/lasing_testing/` |

**Inputs** per design (`data/lasing_testing/<design>/datasets/`):
`harmonics*.npz` (names containing `analysis` skipped; needs `components` and
`amps`), `amp_sweep.npz` (needs `levels`, `level_id`), `superposition.npz`,
`ipc.npz`. All must carry a `components` key with `Ey` in it.

**Outputs:** printed tables, plus one harmonics figure per file via
[`plot_n4_harmonics_distortion`](../plotting/plot_function_n4_harmonics_distortion.md)
in `<design>/figures/` with suffix `_<tag>_Ey_amp<amp>` (`tag` = the part of the
design name before the first `_`).

Printed sections:

- **harmonics** (method D, [`harmonic_specter`](../characterization/n4_harmonics_distortion.md#harmonic_specter) defaults): per amplitude, fundamental, order-3, order-5 and even-order power, order3/fund, THD. Even-order power should be ~0 (odd-only = centrosymmetric saturable nonlinearity).
- **amplitude sweep** (method C, [`amplitude_dependance`](../characterization/n3_amplitude_dependant.md#amplitude_dependance)): per level, probe count, $\lVert\,\lvert y\rvert\,\rVert/\sqrt n/L$, its ratio to the first present level, BLA drift.
- **superposition** (method A): [`n1.report`](../characterization/n1_superposition.md#report).
- **IPC** (method F): [`n6.dambre_ipc`](../characterization/n6_dambre.md#dambre_ipc) on the raw Ey state with default arguments (no PCA reduction, evenly sub-sampled channels); if `ipc.npz` is missing, the count of `ipc.npz.parts/part_*.npz` out of a hard-coded 400.

## Functions

| function | signature | what it does |
|---|---|---|
| `ey_only` | `ey_only(arr, comps) -> ndarray` | slices the Ey block out of a `(..., n_comp·n_pts)` array |
| `comps_of` | `comps_of(d) -> list[str]` | the dataset's `components` as strings |
| `load` | `load(path)` → dict or `None` | `dict(np.load(path, allow_pickle=True))` or `None` |
| `do_harmonics` | `do_harmonics(ds_dir, fig_dir, tag) -> list[dict]` | analyses every harmonics file, writes figures, returns rows sorted by amplitude |
| `main` | `main() -> None` | CLI |
