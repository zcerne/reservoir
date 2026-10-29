# `plotting/test.py`

A scratch script, not a test. It loads `data/lasing_testing/03_n2f_testing/simulation_gpumeep/n2f_map_.npz` (a path relative to the working directory, in the legacy trailing-underscore spelling), prints the `NpzFile` object and shows `E2.T` with `plt.imshow` in an interactive window (`plt.show()`; no Agg backend, no file written).

```bash
# from the repository root, with a display
python plotting/test.py
```

It has no functions, no command line and no assertions; pytest does not collect it (pytest only collects `test_*.py` or `*_test.py` by default).

For the near2far far-field figure use [`plot_simulation.py`](plot_simulation.md), which writes `<sensor>_farfield_<backend>.png`.
