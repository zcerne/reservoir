# `analysis_T/plot_tmatrix_vs_gpumeep.py`

Compares the T-matrix prediction built from **MEEP** basis runs with a **GPUmeep** direct solve of the same 3D design for the same random (seed 42) source amplitude: `source_mnist` (196 source pixels, resolution 20, monitor_2 = a yz plane after the reservoir).

!!! warning "Hard-coded paths and shapes"
    `BASE_MEEP = /home/ziga/Orion/resevoir/data/source_mnist` and `BASE_GPU = /home/ziga/Orion/resevoir/data/source_mnist_run` (the workbox Orion mount). The T prediction is reshaped to `(282, 360)` and cropped to rows `1:281` to match the GPUmeep `(280, 360)` plane. It reads `<BASE_GPU>/simulation/monitor_2.npz`, the pre-SimpleSim layout. No CLI.

## Inputs

| file | use |
|---|---|
| `<BASE_MEEP>/simulation_T/T_matrix.npz` | `T_Ex`, `T_Ey`, `T_Ez`, each `(101520, 196)` (= 282 × 360 rows) |
| `<BASE_GPU>/simulation_data.json` | `source_1.amplitude` (196 values) |
| `<BASE_GPU>/simulation/monitor_2.npz` | `Ex`, `Ey`, `Ez`, `[0]` → `(280, 360)` |

## Output

Per component: intensity correlation $\sum I_p I_g / (\lVert I_p\rVert\lVert I_g\rVert)$, complex correlation after conjugating the GPUmeep field, $\lvert\langle p, \bar g\rangle\rvert/(\lVert p\rVert\lVert g\rVert)$, and the RMS of the peak-normalised intensity difference (printed). Figure `<BASE_GPU>/compare_tmatrix_vs_gpumeep.png`: 3 rows (Ex, Ey, Ez) × 4 columns (raw and peak-normalised intensity of each).

The docstring's finding: MEEP uses the $e^{-i\omega t}$ convention and GPUmeep effectively $e^{+i\omega t}$, so the complex DFT fields differ by complex conjugation; intensities match directly. (This refers to the GPUmeep of that time; the GPUmeep convention may have changed since.)
