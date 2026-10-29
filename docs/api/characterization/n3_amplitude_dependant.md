# `n3_amplitude_dependant`

`characterization/n3_amplitude_dependant.py` — **NONLINEARITY method C**, the
amplitude-dependent best linear approximation (Pintelon–Schoukens). A linear
system's least-squares map $G$ is the same at every drive level; refitting $G$
at several levels and measuring how far it drifts reveals the nonlinearity and
**at what drive it turns on**.

Dataset: `amp_sweep.npz` from
[`generate_amplitude_sweep_data.py`](../data_gen/generate_amplitude_sweep_data.md)
(same input directions, scaled). Used by
[`Validator.amplitude`](class_reservoir_validator.md#amplitude),
[`campaign_report`](../scripts/campaign_report.md) and
[`plot_saturation_compare`](../scripts/plot_saturation_compare.md). Formula:
[Theory](../../theory/characterization.md#n3-amplitude-dependent-bla).

## Functions

### `amplitude_dependance`

```python
amplitude_dependance(data, ref="min", norm_by_scale=False, rcond=None) -> dict
```

| name | type | default | meaning |
|---|---|---|---|
| `data` | dict | — | `levels` `(L,)`; and either flat `inputs` `(ΣM, ...)`, `outputs` `(ΣM, ...)`, `level_id` `(ΣM,)` (index into `levels`), or per-level sequences `inputs[k]`, `outputs[k]` |
| `ref` | `"min"`, `"max"` or int | `"min"` | reference level for the drift |
| `norm_by_scale` | bool | `False` | divide each $G_\ell$ by $L_\ell/L_\text{ref}$ before comparing. The docstring says **leave it False**: the raw least-squares fit is already scale-invariant for a linear map, and normalizing manufactures drift. |
| `rcond` | float or `None` | `None` | `pinv` cut-off |

Per level $G_\ell=Y_\ell^{T}(X_\ell^{T})^{+}$; then
`drift[ℓ]` $=\lVert G_\ell-G_\text{ref}\rVert_F/\lVert G_\text{ref}\rVert_F$ and
`sv_drift[ℓ]` $=\lVert s_\ell-s_\text{ref}\rVert/\lVert s_\text{ref}\rVert$
(singular values truncated to the common length).

**Returns:** `levels`, `drift`, `max_drift`, `sv_drift`, `ref_level`,
`ref_idx`, `n_per_level`, `norm_by_scale`, `linear` (`max_drift < 1e-6`).

!!! note "Reading the intensity view"
    For a linear field followed by $|E|^2$, $Y_\ell\propto L_\ell^2$ and
    $X_\ell\propto L_\ell$, so $G_\ell\propto L_\ell$ and
    `drift` $=L_\ell/L_\text{ref}-1$. A sweep from 1 to 100 then gives
    `max_drift` 99 exactly: that is the readout, not the medium. Cached
    `01_2D_director` `n3_intensity.max_drift` is 99.0 (field 0.0).

!!! warning
    Each $G_\ell$ is fitted on only that level's probes. With few probes per
    level (`--n_probes 3` in the overnight scripts) and many input features the
    fit is underdetermined and the drift reflects the minimum-norm solution.
    Keep `n_probes` ≥ the number of input features.

### `report`

```python
report(res) -> str
```

Level count, reference level, the per-level drift list `level:drift`, the
maximum drift and the verdict.

## Internal helpers

| name | what it does |
|---|---|
| `_fit_G(X, Y, rcond=None)` | `Y.T @ pinv(X.T)` for probe sets `X (M, f_in)`, `Y (M, f_out)` |

## Recorded results

- 04 (LC) vs 03b (isotropic): the two designs saturate almost identically, so the nonlinearity comes from the dye gain, not the LC (docstring of [`plot_saturation_compare.py`](../scripts/plot_saturation_compare.md)).
- Cached: `05_linearNN` max drift 0.828, `06_nonlinearNN` 0.989.
