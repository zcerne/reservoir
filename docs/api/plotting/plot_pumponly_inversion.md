# `plotting/plot_pumponly_inversion.py`

Inversion laid down by the pump **pulse** in `block_iso_gain/02`, from a pump-only run (signal source silenced). Design 01 starts uniformly inverted and a CW area pump holds it there; 02 replaces that with one guided pulse, which deposits inversion only where it has not yet been absorbed, so the medium becomes a gradient rather than a slab. The figure shows what the signal actually flies through.

Both world lines are drawn on the map: pump and signal move at c/n through the same medium, so the signal never catches the pump front; it only sees the wake, 20 time units behind.

## Command line

```text
python plotting/plot_pumponly_inversion.py --npz NPZ [--out OUT]
```

| flag | default | meaning |
|---|---|---|
| `--npz` | **required** | reduced N3 map |
| `--out` | `<repo>/data/reservoir_types/pumponly_inversion_02.png` | figure path |

**Input:** an npz with `x` (µm through the block), `t` (MEEP time) and `n3` (`(n_t, n_x)`), the N3 population of `pop_monitor_<suffix>.npz` averaged over the reservoir's y extent. *No script in the repository writes this file;* it was produced separately (see [known issues](../../known-issues-plotting.md)).

**Outputs:** `<out>` (160 dpi) and `<out>.pdf`. Prints the block mean, entry and exit inversion at t = 100.

| panel | content |
|---|---|
| left | N3(x, t) in % of full inversion (`magma`, 0–100 %), with the pump world line (from t = 0) and the signal world line (from `SIGNAL_START`) at speed 1/n |
| right | N3(x) profiles at `PROFILE_TIMES`, with an arrow quoting the exit value at t = 100 taken 0.5 µm inside the block, and the entry/exit gradient |

```bash
python plotting/plot_pumponly_inversion.py --npz <n3_map_pumponly.npz>
```

## Constants

| name | value | meaning |
|---|---|---|
| `FULL` | `30.0` | population density per cell when fully inverted (normalisation to %) |
| `N_INDEX` | `1.5` | block index, sets both world-line slopes |
| `SIGNAL_START` | `20.0` | `source_1.start_time` in design 02 |
| `PROFILE_TIMES` | `[10, 20, 30, 60, 100]` | profile times |

## Notes

- `FULL`, `N_INDEX` and `SIGNAL_START` are design-02 values in the code, not read from the design.
- The docstring mentions "plus the whole-block N(t) trace"; the script reads only `x`, `t`, `n3`.
- The printed exit value uses the last cell (`n3[j100][-1]`), which the plot comment says reads exactly zero because the block stops short of the last cells; the figure uses the value 0.5 µm inside.
