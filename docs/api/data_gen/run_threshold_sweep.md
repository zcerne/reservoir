# `data_gen/run_threshold_sweep.py`

!!! warning "Reads a path that `open_reservoir` no longer writes"
    After the forward it loads `<design>/simulation/monitor_2.npz`. The current [`open_reservoir`](gen_common.md#open_reservoir) writes `<design>/simulation_<backend>/monitor_2_<tag>.npz`, so on this branch the load fails unless a stale legacy file is present (then it would read the wrong run). The design family it targets (`thr_*` under `reservoir_clasifications`, pump in `source_2`, `reservoir.sted.SGMA`) belongs to the July 2026 STED-threshold campaign.

Pump-threshold sweep: one forward run per `thr_*` design, saving the energy of the output spectrum at the emission line against the pump amplitude.

## CLI

| flag | default | meaning |
|---|---|---|
| `--designs` | required | comma-separated design names |
| `--base` | `data/reservoir_clasifications` | parent folder of the designs |

```bash
python data_gen/run_threshold_sweep.py --designs thr_s006_p50,thr_s006_p100
```

## Procedure

For each design: skip if `<design>/simulation/threshold_point.npz` exists; otherwise `open_reservoir(path, ["Ey"])`, `forward(source_1.amplitude)` (return value unused), then read `Ey` of shape `(n_lam, n_y)` from `monitor_2.npz` and compute `spec = sqrt(sum_y |Ey|^2)` per frequency.

## Output

`<design>/simulation/threshold_point.npz`:

| key | meaning |
|---|---|
| `pump` | `source_2.amplitude[0]` |
| `sgma` | `reservoir.sted.SGMA` |
| `out_energy` | $\sum \lvert E_y\rvert^2$ over all bins and pixels |
| `out_peak` | `max(spec)` |
| `spec` | per-frequency norm |
| `freqs` | `monitor_2` frequencies |

The docstring lists the keys without `freqs`; the code saves `freqs` too.
