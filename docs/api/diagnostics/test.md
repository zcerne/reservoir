# `test` (diagnostics)

`diagnostics/test.py` — despite its name, not a test: a plotting scratch script
for `data/lasing_testing/01_basic_test`. It reads the gpumeep outputs from the
Orion mount and saves four figures into the Nextcloud checkout.

**Inputs** (`/home/ziga/Orion/resevoir/data/lasing_testing/01_basic_test/`):
`simulation_data.json` (resolution), `simulation_gpumeep/pop_monitor.npz`
(`times`, `levels`, `N` shaped `(n_times, 4, Nx, Ny)` over the full grid),
`snapshot_1.npz` (`t`, `Ex`, `Ey`, `Ez`, `(n_snaps, nx, ny)`, cropped to the
sensor box), `monitor_1.npz`, `monitor_2.npz` (`freqs`, `Ex`, `Ey`, `Ez`).

**Outputs** (`data/lasing_testing/01_basic_test/figures/` in the Nextcloud repo):

| file | content |
|---|---|
| `pop_snapshot.png` | the 4 level populations at the time of maximum total $N_1$ |
| `pop_totals.png` | grid-summed population of each level and their sum vs time |
| `snapshot_intensity.png` | $\lvert E\rvert^2$ of every snapshot, common colour scale |
| `monitor_spectra.png` | $\sum\lvert E\rvert^2$ along each monitor line vs wavelength |
| `monitor_profiles.png` | $\lvert E(y)\rvert^2$ at the bin nearest 500 nm, input vs output |

```bash
python diagnostics/test.py
```

Defines one helper, `savefig_workbox(name)` (saves the current figure at 140 dpi).
