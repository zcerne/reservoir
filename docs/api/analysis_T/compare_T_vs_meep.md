# `analysis_T/compare_T_vs_meep.py`

Compares the T-matrix prediction $E = T a$ for the design's own source amplitude $a$ with a direct MEEP run of the same design. This is the validity check of the T-matrix shortcut for a linear (passive) reservoir.

```bash
python analysis_T/compare_T_vs_meep.py <design>        # default data/test2D
```

## Inputs

| file | keys |
|---|---|
| `<design>/simulation_data.json` | amplitude of the first `class: "source"` object (scalar wrapped in a list) |
| `<design>/simulation_T/T_matrix.npz` | `T_Ey`, `T_Ex`, `T_Ez` |
| `<design>/simulation/monitor_2.npz` | `Ey`, `Ex`, `Ez` (any missing one is taken as zeros), flattened |

## Procedure and output

$E_c^T = T_c\,a$ for $c \in \{y, x, z\}$, $I^T = \sum_c |E_c^T|^2$, and the same from MEEP. Both intensities are truncated to the shorter length and peak-normalised; the script prints max and sum of each, the Pearson correlation and the RMSE of the normalised intensities, and saves `<design>/figures/T_vs_meep_comparison.png`: per component, $|E|^2$ and phase along $y$ for both.

## Gotchas

- The T-matrix is **not** divided by `run_until` here (unlike `fun_training.py` and `class_cavity_T.py`); absolute values differ, the normalised comparison does not.
- The y axis is drawn as `linspace(-10, 10, N)` regardless of the real monitor size.
- `simulation/monitor_2.npz` is the pre-SimpleSim output path; SimpleSim writes `simulation_<backend>/monitor_2[_<suffix>].npz`. For a current run, copy or link the file, or edit the path.
- The phase comparison assumes both solvers use the same time-Fourier sign convention; for GPUmeep fields see [`plot_tmatrix_vs_gpumeep.py`](plot_tmatrix_vs_gpumeep.md) (GPUmeep complex field = conjugate of MEEP's in that comparison).
