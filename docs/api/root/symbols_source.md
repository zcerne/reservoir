# `symbols_source.py`

Adds the source type `"symbols"` to SimpleSim: a CW carrier at `lam` whose amplitude is **piecewise constant**, one random value per symbol of length `symbol_length` (MEEP time units). It is the input of the memory-curve experiment ([`analysis_T/memory_curve.py`](../analysis_T/memory_curve.md)).

It lives in this repo, not in SimpleSim, because it is a reservoir-computing protocol rather than a general source. SimpleSim provides `Simulation.SOURCE_TYPES` for exactly this purpose: a dict from the JSON `source_type` string to a `Source` subclass.

The symbol sequence is not written to disk. It is regenerated from the seed with [`symbol_sequence`](#symbol_sequence) on the analysis side.

## JSON

A normal SimpleSim source object, plus:

| key | type | default | meaning |
|---|---|---|---|
| `source_type` | str | — | `"symbols"` |
| `symbol_length` | float | — (required) | symbol duration $T$ in MEEP time units |
| `amp_range` | `[lo, hi]` | `[0.5, 1.5]` | each symbol amplitude $u_n \sim U[\text{lo}, \text{hi}]$ |
| `seed` | int | `0` | sequence seed |
| `end_time` | float | `_run_until` (SimpleSim injects the top-level `run_until`), else 100 | source end time; also sets the sequence length |

Example (from `data/memory_testing/mem_R0.5_p150_s0`):

```json
"source_1": {"class": "source",
             "position": {"on_object": "guide_1", "position": "left", "size": [0.0, 10.0, 0.0]},
             "amplitude": [10.0, 10.0], "component": "Ey",
             "source_type": "symbols", "lam": 0.55,
             "symbol_length": 95.0, "amp_range": [0.5, 1.5], "seed": 0}
```

The carrier amplitude list (`amplitude`) still sets the strip layout and the per-strip scale; the symbol value multiplies the source time function.

## Functions

### `symbol_sequence`

```python
symbol_sequence(seed: int, n_sym: int, amp_range=(0.5, 1.5)) -> np.ndarray
```

`np.random.default_rng(int(seed)).uniform(lo, hi, n_sym)`: the exact sequence a run with this seed used, provided `n_sym` matches. The source uses `n_sym = ceil(end_time / symbol_length) + 1`.

### `register`

```python
register() -> None
```

Defines `SymbolsSource(simplesim.source.Source)` and sets `Simulation.SOURCE_TYPES["symbols"] = SymbolsSource`. This changes the class attribute, so it applies to every `Simulation` built afterwards in the process. [`run.py`](run.md) and [`_run_pumponly.py`](run_pumponly.md) call it before constructing their simulation.

`SymbolsSource._set_source()` defers to the parent for any other `source_type`. For `"symbols"` it builds

$$s(t) = u_{\lfloor t/T\rfloor}\; e^{-2\pi i f_0 t},\qquad f_0 = 1/\text{lam},$$

with the index clamped to the last symbol (and to 0 for $t<0$), as `mp.CustomSource(src_func=..., end_time=end_time)`.

## Gotchas

- **MEEP only.** If the engine module has no `CustomSource` (GPUmeep), it raises `NotImplementedError("source_type 'symbols' needs the MEEP backend ...")`. The `mem_*` design JSONs say `"solver": "gpumeep"`, but `run.py` without `--backend` uses MEEP (see the [`run.py` warning](run.md#gotchas)), and `memory_curve.py` reads `simulation_meep/point_snap.npz`.
- The dataset generators in `data_gen/` do not call `register()`; a design using `"symbols"` works only through `run.py` or `_run_pumponly.py`.
