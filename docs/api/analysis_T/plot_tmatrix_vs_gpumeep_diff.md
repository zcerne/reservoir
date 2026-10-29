# `analysis_T/plot_tmatrix_vs_gpumeep_diff.py`

Difference maps between the MEEP T-matrix prediction and the GPUmeep direct solve for `source_mnist`, seed-42 amplitude. Same inputs, hard-coded paths and reshape as [`plot_tmatrix_vs_gpumeep.py`](plot_tmatrix_vs_gpumeep.md).

Five columns per row (Ex, Ey, Ez):

1. $|E|^2$ from MEEP $T\cdot a$, peak-normalised;
2. $|E|^2$ from GPUmeep, peak-normalised;
3. absolute difference of the two;
4. signed difference (MEEP − GPUmeep), symmetric colour scale;
5. amplitude ratio $|E_\text{MEEP}|/|E_\text{GPU}|$, masked where $|E_\text{GPU}| < 0.1\max$, colour range $[0.7, 1.3]\times$ median. A constant ratio means a pure global normalisation; spatial variation shows where the solvers disagree.

Printed per component: peak-normalised RMS, max difference, intensity correlation, median amplitude ratio. Figure: `<BASE_GPU>/compare_tmatrix_vs_gpumeep_diff.png`. No CLI.
