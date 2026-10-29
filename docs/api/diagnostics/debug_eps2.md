# `debug_eps2`

`diagnostics/debug_eps2.py` — same as [`debug_eps`](debug_eps.md) but keeps an
existing config-2 folder (reuses the cached LC field, `ensure_lc` only fills it
in if missing). Prints `eps_averaging` and the MEEP maximum $|E_y|$ at
`monitor_2`.

!!! warning "Does not run on the current tree"
    Imports `ladder.ladder` (moved to the GPUmeep repository in commit `1bf5189`,
    2026-07-15) and `class_simulation` / `class_simulation_gpu` (removed from
    the repo root in commit `4d17990`, 2026-07-28), with the root hard-coded as
    `/home/cernez/resevoir`. Kept as a record of the July 2026 GPUmeep-vs-MEEP
    parity work; see [Tests and diagnostics](../../tests.md#diagnostics).

```bash
python diagnostics/debug_eps2.py
```
