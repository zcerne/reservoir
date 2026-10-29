# `analysis_T/echo_energies.py`

Echo energies $E_0$ (transmitted pulse), $E_1$, $E_2$, … of a cavity design from a point snapshot of a decay run. Used for the pump ladder (gain vs pump) and the probe-amplitude ladder (saturation: $E_1/E_0$, $E_2/E_1$ vs amplitude).

$$E_k = \int_{t_0 + kT_\text{rt} - T_\text{rt}/2}^{t_0 + kT_\text{rt} + T_\text{rt}/2} \text{env}(t)\,dt,\qquad \text{env} = E_y^2 \text{ smoothed over ~2 optical periods},$$

where $t_0$ is the peak of the envelope within the first `--t-first` time units (the transmitted pulse) and $T_\text{rt}$ the round-trip time.

## CLI

| flag | default | meaning |
|---|---|---|
| `folders` (positional, 1+) | — | design folders |
| `--T-rt` | `95.0` | round-trip time in MEEP time units |
| `--t-first` | `120.0` | window in which the transmitted peak is searched |
| `--n-echoes` | `3` | echoes after $E_0$ |

```bash
python analysis_T/echo_energies.py \
    data/memory_testing/decayamp_p150_R0.5_a* \
    data/final_reservoir_comparison/05_adding_mirror \
    --n-echoes 3
```

The docstring example also passes `--label-re 'a([0-9.]+)$|mirror'`; that flag is **not defined** in the parser and argparse exits with an error. Omit it. The amp-10 rung of the probe ladder is the characterised cavity itself, stored as `final_reservoir_comparison/05_adding_mirror` (moved there 2026-07-30), hence the two globs.

## Input

`<folder>/simulation_meep/point_snap.npz` with `t` and `Ey` (column 0 used). Folders without it print `(no point_snap)`.

## Output

A table on stdout: design name, $t_0$, $E_0 \ldots E_n$, $E_1/E_0$, $E_2/E_1$.

## Functions

### `envelope`

```python
envelope(ey, dt, periods=2.0, lam=0.55) -> ndarray
```

Moving average of $E_y^2$ over `max(3, round(periods·lam/dt))` samples (`mode="same"`); one optical period is `lam` time units.

### `echo_energies`

```python
echo_energies(folder, T_rt=95.0, t_first=120.0, n_echoes=3) -> (t0, E)
```

Returns the transmitted-peak time and the list of window energies.

### `main`

Parses the CLI and prints the table.

The values 95 t.u. and λ = 0.55 match the `mem_*` / `decay*` cavity designs (`symbol_length: 95`, signal at 0.55 µm).
